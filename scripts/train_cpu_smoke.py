"""Bounded real-data CPU training smoke test (not an accuracy benchmark)."""
from __future__ import annotations

import gc
import json
import math
import random
import shutil
from collections import defaultdict, Counter
from pathlib import Path

import torch
from datasets import load_dataset
from huggingface_hub import hf_hub_download, list_repo_files

from nl2sql.datasets.acquire import DatasetAcquisitionResult
from nl2sql.datasets.prepare import prepare_records
from nl2sql.pipeline import NL2SQLPipeline
from nl2sql.compiler.query_plan import abstract_query
from nl2sql.models.structured_parser import StructuredParser

DB_REPO = "prem-research/spider"
DB_REV = "2abe051bece3132d964271f79dc8589a84e63d06"
ROOT = Path("workspace/cpu-smoke")
RUN = ROOT / "run"


def main() -> None:
    torch.set_num_threads(2)
    rng = random.Random(42)
    ROOT.mkdir(parents=True, exist_ok=True)
    pipeline = NL2SQLPipeline.from_config_file(
        "configs/default_train.yaml",
        overrides={
            "data": {"data_dir": str(ROOT / "data"), "use_bird": False,
                     "use_spider": True, "val_ratio_by_db": 0.2,
                     "max_distinct_values_per_col": 100},
            "models": {"linker_max_length": 512, "verifier_max_length": 256},
            "training": {"stage": "all", "device": "cpu", "epochs": 3,
                         "batch_size": 2, "grad_accum_steps": 2,
                         "mixed_precision": "no", "num_workers": 0,
                         "resume_from": None, "output_dir": str(RUN),
                         "keep_last_k_checkpoints": 1},
            "hub": {"enabled": False},
        },
    )
    available = set(list_repo_files(DB_REPO, repo_type="dataset", revision=DB_REV))

    def pick(split: str, count: int, db_count: int, excluded: set[str]) -> list[dict]:
        groups = defaultdict(list)
        for index, row in enumerate(load_dataset("xlangai/spider", split=split)):
            db = row["db_id"]
            if db not in excluded and f"database/{db}/{db}.sqlite" in available:
                groups[db].append({"id": f"spider_{split}_{index}", "source": "spider",
                                   "db_id": db, "question": row["question"],
                                   "sql": row["query"], "evidence": ""})
        eligible = sorted(db for db, rows in groups.items() if len(rows) >= count)
        if len(eligible) < db_count:
            raise RuntimeError(f"Insufficient eligible databases for {split}: {eligible}")
        result = []
        for db in eligible[:db_count]:
            result.extend(rng.sample(groups[db], count))
        return result

    train = pick("train", 40, 25, set())
    test = pick("validation", 20, 5, {r["db_id"] for r in train})
    db_root = ROOT / "databases"
    for db in sorted({r["db_id"] for r in train + test}):
        src = hf_hub_download(DB_REPO, f"database/{db}/{db}.sqlite",
                              repo_type="dataset", revision=DB_REV)
        dest = db_root / db / f"{db}.sqlite"
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dest)

    def write_jsonl(name: str, rows: list[dict]) -> Path:
        path = ROOT / name
        path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        return path

    pipeline.acq = DatasetAcquisitionResult(
        spider_train_jsonl=write_jsonl("train.jsonl", train),
        spider_dev_jsonl=write_jsonl("test.jsonl", test), spider_db_root=db_root,
    )
    (pipeline.train_records, pipeline.val_records, pipeline.test_records,
     pipeline.caches) = prepare_records(pipeline.acq, ROOT / "caches",
                                        val_ratio_by_db=0.2, seed=42,
                                        max_distinct_per_col=100)
    for name, count in (("train", 500), ("val", 100), ("test", 100)):
        rows = getattr(pipeline, f"{name}_records")
        if len(rows) < count:
            raise RuntimeError(f"{name}: requested {count}, prepared {len(rows)}")
        # Round-robin sampling retains every selected database after preparation.
        groups = defaultdict(list)
        for row in rows:
            groups[row.db_id].append(row)
        selected = []
        while len(selected) < count:
            for db in sorted(groups):
                if groups[db] and len(selected) < count:
                    selected.append(groups[db].pop())
        setattr(pipeline, f"{name}_records", selected)
    splits = {name: {"count": len(rows), "databases": sorted({r.db_id for r in rows})}
              for name, rows in (("train", pipeline.train_records),
                                 ("val", pipeline.val_records),
                                 ("test", pipeline.test_records))}
    assert all(v["count"] > 0 for v in splits.values()), splits
    assert len(set(db for v in splits.values() for db in v["databases"])) == sum(
        len(v["databases"]) for v in splits.values()), splits
    report = {"dataset": "Spider", "database_mirror_revision": DB_REV,
              "models": pipeline.cfg.models.model_dump(), "splits": splits,
              "stages": {}}

    def save() -> None:
        (ROOT / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False),
                                         encoding="utf-8")
        print(json.dumps(report, indent=2, allow_nan=False), flush=True)

    save()
    for stage in ("embedder", "linker", "parser", "verifier"):
        print(f"=== REAL CPU TRAINING: {stage} ===", flush=True)
        result = pipeline.train(stage=stage)[stage]
        assert result["history"], result
        assert result["history"][-1]["global_step"] > 0, result
        assert math.isfinite(result["best_val_loss"]), result
        assert Path(result["artifact_dir"]).is_dir(), result
        if stage == "parser":
            assert result["train_supported"] > 0, result
        report["stages"][stage] = result
        save()
        gc.collect()
    parser = StructuredParser.from_pretrained_dir(RUN / "artifacts" / "parser")
    catalog = {entry.plan for entry in parser.entries}
    for split in ("val", "test"):
        diagnostics = {"abstention_reasons": Counter(), "reference_plan_coverage": Counter(), "questions": []}
        def observe(record, prediction):
            label = abstract_query(record.sql, pipeline.caches[record.db_id][0])
            coverage = ("unsupported_sql" if label is None else
                        "seen_plan" if label.plan in catalog else "unseen_plan")
            diagnostics["reference_plan_coverage"][coverage] += 1
            diagnostics["abstention_reasons"][prediction["reason"]] += 1
            diagnostics["questions"].append({
                "id": record.id, "db_id": record.db_id, "question": record.question,
                "reference_sql": record.sql, "reference_coverage": coverage,
                "prediction": prediction,
            })
        metrics = pipeline.evaluate(split=split, prediction_observer=observe)
        assert metrics.total_examples == splits[split]["count"]
        report[split] = metrics.model_dump()
        report[f"{split}_diagnostics"] = diagnostics
        save()


if __name__ == "__main__":
    main()

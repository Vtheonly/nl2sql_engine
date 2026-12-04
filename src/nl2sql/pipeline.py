from __future__ import annotations

import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any, Optional, Callable

from nl2sql.artifacts.hub import HubArtifactManager
from nl2sql.artifacts.store import HubStore, fingerprint, code_versions, dependency_versions, inventory, atomic_json
from nl2sql.artifacts.cache import ArtifactCache, record_key
from nl2sql.config import EngineConfig, load_config, save_config
from nl2sql.datasets.acquire import DatasetAcquisitionResult, acquire_all_datasets
from nl2sql.datasets.prepare import ExampleRecord, load_minidev_records, prepare_records
from nl2sql.db.introspect import SchemaBundle
from nl2sql.db.value_index import ValueIndex
from nl2sql.engine import NL2SQLEngine
from nl2sql.evaluation.evaluator import EvalMetrics, NL2SQLEvaluator
from nl2sql.training.trainer import NL2SQLTrainer
from nl2sql.utils.logging import get_logger

logger = get_logger(__name__)


class NL2SQLPipeline:
    """Single public orchestration facade exposed to notebooks and CLI scripts."""

    def __init__(self, cfg: EngineConfig, store=None) -> None:
        self.cfg = cfg
        self.acq: Optional[DatasetAcquisitionResult] = None
        self.train_records: list[ExampleRecord] = []
        self.val_records: list[ExampleRecord] = []
        self.test_records: list[ExampleRecord] = []
        self.minidev_records: list[ExampleRecord] = []
        self.caches: dict[str, tuple[SchemaBundle, ValueIndex]] = {}

        run_dir = Path(cfg.training.output_dir)
        run_dir.mkdir(parents=True, exist_ok=True)
        save_config(cfg, run_dir / "config_snapshot.yaml")
        self.store = store or (HubStore(cfg.hub).initialize() if cfg.hub.enabled else None)
        self.cache = ArtifactCache(Path(cfg.work_dir) / "cache", self.store)
        self._stage_keys = {}

    @classmethod
    def from_config_file(cls, path: str | Path, overrides: Optional[dict] = None) -> "NL2SQLPipeline":
        return cls(load_config(path, overrides=overrides))

    def prepare_data(self) -> dict[str, int]:
        self.acq = (acquire_all_datasets(self.cfg.data, artifact_cache=self.cache)
                    if self.store and self.cfg.hub.persist_raw else acquire_all_datasets(self.cfg.data))
        cache_dir = Path(self.cfg.data.data_dir) / "schema_caches"
        self.train_records, self.val_records, self.test_records, self.caches = prepare_records(
            self.acq,
            cache_dir=cache_dir,
            val_ratio_by_db=self.cfg.data.val_ratio_by_db,
            seed=self.cfg.seed,
            max_distinct_per_col=self.cfg.data.max_distinct_values_per_col,
            artifact_cache=self.cache if self.cfg.hub.cache_enabled else None,
            shard_size=self.cfg.data.preprocessing_shard_size,
            max_samples_per_split=self.cfg.data.max_samples_per_split,
        )
        # BIRD mini-dev shares the dev database caches; expose it as its own split so
        # the downloaded benchmark is actually usable (previously dead on disk).
        self.minidev_records = load_minidev_records(self.acq, self.caches)
        summary = {
            "train_examples": len(self.train_records),
            "val_examples": len(self.val_records),
            "test_examples": len(self.test_records),
            "minidev_examples": len(self.minidev_records),
            "cached_databases": len(self.caches),
        }
        logger.info("Prepared data summary: %s", summary)
        if self.cfg.data.max_samples_per_split:
            self.minidev_records = self.minidev_records[:self.cfg.data.max_samples_per_split]
            summary["minidev_examples"] = len(self.minidev_records)
        split_dir = Path(self.cfg.work_dir) / "split_manifest"
        atomic_json(split_dir / "splits.json", {
            name: [r.id for r in getattr(self, name + "_records")]
            for name in ("train", "val", "test", "minidev")})
        if self.store:
            self.store.publish("datasets/splits", fingerprint(record_key(self.train_records),
                               record_key(self.val_records), record_key(self.test_records)), split_dir)
        return summary

    def status(self):
        rows = [{"stage": "storage", "status": "Completed" if self.store else "Local only",
                 "detail": self.store.repo_id if self.store else str(self.cfg.work_dir)}]
        if self.store:
            for namespace in ("preprocessing/schemas", "datasets/processed", "preprocessing/tokenized", "training/stages", "evaluation"):
                count = sum(f.rfilename.startswith("manifests/" + namespace + "/") for f in self.store._info.siblings)
                rows.append({"stage": namespace, "status": "Cached" if count else "Pending",
                             "detail": f"{count} manifests; compatibility checked before reuse"})
        for stage in ("embedder", "linker", "parser", "verifier"):
            rows.append({"stage": stage, "status": "Pending", "detail": "Will restore or resume compatible state after data inspection"})
        return rows

    def _stage_key(self, stage):
        fields = {
            "embedder": ["embedder_model_id"],
            "linker": ["linker_model_id", "linker_max_length", "linker_recall_pos_weight"],
            "parser": ["parser_max_plans"],
            "verifier": list(self.cfg.models.model_fields),
        }[stage]
        model_cfg = {k: getattr(self.cfg.models, k) for k in fields}
        tcfg = self.cfg.training.model_dump(mode="json", exclude={"output_dir", "stage", "resume_from", "log_every_steps", "num_workers", "keep_last_k_checkpoints", "save_every_steps"})
        upstream = {}
        if stage == "verifier":
            upstream = {st: inventory(Path(self.cfg.training.output_dir) / "artifacts" / st)
                        for st in ("embedder", "linker", "parser")}
        return fingerprint(stage, record_key(self.train_records), record_key(self.val_records),
                           model_cfg, tcfg, self.cfg.seed, self.cfg.data.schema_perturbation_prob,
                           code_versions("training/trainer.py", "training/checkpoint.py",
                                         "models/structured_parser.py", "compiler/query_plan.py"),
                           dependency_versions(), upstream)

    def _sync_stage(self, stage):
        if self.store is None:
            return
        run = Path(self.cfg.training.output_dir)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for rel in (f"artifacts/{stage}", f"checkpoints/{stage}"):
                src = run / rel
                if src.is_dir():
                    shutil.copytree(src, folder / rel, copy_function=shutil.copy2)
            for rel in (f"completed/{stage}.json", "config_snapshot.yaml", f"metrics/{stage}.jsonl"):
                src = run / rel
                if src.is_file():
                    (folder / rel).parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(src, folder / rel)
            self.store.publish("training/stages", self._stage_keys[stage], folder)

    def train(self, stage: Optional[str] = None) -> dict[str, Any]:
        if not self.train_records:
            self.prepare_data()
        target_stage = stage or self.cfg.training.stage
        trainer = NL2SQLTrainer(self.cfg)
        trainer.artifact_cache = self.cache if self.cfg.hub.cache_enabled else None
        run = Path(self.cfg.training.output_dir)
        sync_counts = {}
        def on_checkpoint(stage, path):
            sync_counts[stage] = sync_counts.get(stage, 0) + 1
            meta = json.loads((path / "meta.json").read_text())
            if meta["batch_idx_in_epoch"] == 0 or sync_counts[stage] % self.cfg.hub.sync_every_checkpoints == 0:
                self._sync_stage(stage)
        trainer.ckpt_mgr.on_save = on_checkpoint
        stages = ["embedder", "linker", "parser", "verifier"] if target_stage == "all" else [target_stage]
        results: dict[str, Any] = {}
        for st in stages:
            logger.info("Starting component: %s", st)
            key = self._stage_key(st)
            self._stage_keys[st] = key
            done = run / "completed" / f"{st}.json"
            identity = run / "identities" / f"{st}.json"
            if identity.exists() and json.loads(identity.read_text()).get("key") != key:
                # Keep incompatible bytes out of automatic resume. Remote artifacts
                # remain available under their original component fingerprint.
                for rel in (f"artifacts/{st}", f"checkpoints/{st}"):
                    shutil.rmtree(run / rel, ignore_errors=True)
                done.unlink(missing_ok=True)
            if self.store and self.cfg.training.resume_from:
                with tempfile.TemporaryDirectory() as tmp:
                    restored = Path(tmp) / "state"
                    if self.store.restore("training/stages", key, restored):
                        shutil.copytree(restored, run, dirs_exist_ok=True)
            atomic_json(identity, {"key": key})
            if done.exists() and self.cfg.training.resume_from:
                saved = json.loads(done.read_text())
                if saved.get("key") == key and saved.get("files") == inventory(run / "artifacts" / st):
                    results[st] = saved["result"]
                    results[st]["artifact_dir"] = str(run / "artifacts" / st)
                    logger.info("Skipped because already completed: %s", st)
                    continue
            if st == "embedder":
                results[st] = trainer.train_embedder(self.train_records, self.val_records, self.caches)
            elif st == "linker":
                results[st] = trainer.train_linker(self.train_records, self.val_records, self.caches)
            elif st == "parser":
                results[st] = trainer.train_parser(self.train_records, self.val_records, self.caches)
            elif st == "verifier":
                results[st] = trainer.train_verifier(self.train_records, self.val_records, self.caches)
            else:
                raise ValueError(f"Unknown training stage: {st}")
            atomic_json(done, {"key": key, "result": results[st], "files": inventory(run / "artifacts" / st)})
            self._sync_stage(st)
        return results

    def evaluate(
        self,
        split: str = "test",
        use_oracle_evidence: bool = False,
        max_samples: Optional[int] = None,
        prediction_observer: Optional[Callable[[ExampleRecord, dict[str, Any]], None]] = None,
    ) -> EvalMetrics:
        if not self.caches:
            self.prepare_data()
        if split == "val":
            records = self.val_records
        elif split == "minidev":
            records = self.minidev_records
        else:
            records = self.test_records
        if max_samples is not None:
            records = records[:max_samples]

        eval_key = fingerprint(split, use_oracle_evidence, record_key(records),
                               inventory(Path(self.cfg.training.output_dir) / "artifacts"),
                               self.cfg.models.model_dump(), code_versions("engine.py", "evaluation/evaluator.py"),
                               dependency_versions())
        progress = Path(self.cfg.work_dir) / "evaluation" / eval_key
        if self.store:
            self.store.restore("evaluation", eval_key, progress)
        report = progress / "metrics.json"
        predictions_file = progress / "predictions.json"
        predictions = json.loads(predictions_file.read_text()) if predictions_file.is_file() else {}
        if report.exists():
            if prediction_observer:
                for rec in records:
                    prediction_observer(rec, predictions[rec.id])
            logger.info("Evaluation already completed: %s", split)
            return EvalMetrics.model_validate_json(report.read_text())
        art_dir = Path(self.cfg.training.output_dir) / "artifacts"
        engine = NL2SQLEngine(self.cfg, artifacts_dir=art_dir, device=self.cfg.training.device)
        for db_id, (bundle, v_idx) in self.caches.items():
            db_paths = [r.db_path for r in records if r.db_id == db_id]
            sqlite_p = db_paths[0] if db_paths else None
            engine.db_registry[db_id] = (bundle, v_idx, sqlite_p)

        def predict(rec: ExampleRecord) -> dict[str, Any]:
            prediction = predictions.get(rec.id)
            if prediction is None:
                prediction = engine.answer(
                    db_id=rec.db_id, question=rec.question,
                    evidence=rec.evidence if use_oracle_evidence else "",
                ).model_dump()
                predictions[rec.id] = prediction
                atomic_json(predictions_file, predictions)
                if self.store and len(predictions) % self.cfg.data.preprocessing_shard_size == 0:
                    self.store.publish("evaluation", eval_key, progress)
            logger.info("Prediction %s: abstained=%s reason=%s", rec.id,
                        prediction.get("abstained"), prediction.get("reason"))
            if prediction_observer is not None:
                prediction_observer(rec, prediction)
            return prediction

        evaluator = NL2SQLEvaluator()
        try:
            metrics = evaluator.evaluate(
                records, predict_fn=predict,
                dataset_name=f"{split}_{'with_evidence' if use_oracle_evidence else 'no_evidence'}",
            )
            atomic_json(report, metrics.model_dump())
        finally:
            if self.store and progress.exists():
                self.store.publish("evaluation", eval_key, progress)
        eval_dir = Path(self.cfg.training.output_dir) / "eval"
        eval_dir.mkdir(parents=True, exist_ok=True)
        (eval_dir / f"{metrics.dataset_name}.json").write_text(metrics.model_dump_json(indent=2), encoding="utf-8")
        return metrics

    def push_artifacts(self) -> Optional[str]:
        if self.store:
            for stage in self._stage_keys:
                self._sync_stage(stage)
            folder = Path(self.cfg.training.output_dir)
            logs = folder / "logs"
            if logs.is_dir():
                self.store.publish("logs", fingerprint(self.cfg.hub.run_name), logs)
            return f"https://huggingface.co/{'datasets/' if self.store.repo_type == 'dataset' else ''}{self.store.repo_id}"
        mgr = HubArtifactManager(self.cfg.hub)
        return mgr.push_run_artifacts(self.cfg.training.output_dir)


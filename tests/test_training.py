"""Training pipeline tests: multi-stage trainer, checkpoint resume, evaluator metrics,
and full pipeline orchestration (the exact surface the notebook drives)."""

import json
from pathlib import Path

import pytest
import torch

from nl2sql.datasets.prepare import ExampleRecord, build_db_caches, extract_gold_schema_targets
from nl2sql.evaluation.evaluator import NL2SQLEvaluator, execute_sqlite_readonly, results_equivalent
from nl2sql.training.checkpoint import CheckpointManager
from nl2sql.training.loop import TrainingLoop as NL2SQLTrainer

from conftest import WAREHOUSE_DDL, create_sqlite


def _make_records(db_paths: dict[str, Path], caches: dict) -> list[ExampleRecord]:
    specs = {
        "shop": [
            ("How many open tickets for Alice?", "SELECT COUNT(*) FROM tickets WHERE status = 'open'"),
            ("What is the total order amount for Bob?", "SELECT SUM(amount) FROM orders JOIN customers ON orders.customer_id = customers.id WHERE customers.name = 'Bob'"),
        ],
        "warehouse": [
            ("Total revenue of all stores", "SELECT SUM(revenue) FROM sales"),
            ("How many stores are in the East region?", "SELECT COUNT(*) FROM stores JOIN regions ON stores.region_id = regions.id WHERE regions.region_name = 'East'"),
        ],
    }
    records: list[ExampleRecord] = []
    for db_id, db_path in db_paths.items():
        bundle, _ = caches[db_id]
        for i, (q, sql) in enumerate(specs[db_id]):
            g_tbls, g_cols = extract_gold_schema_targets(sql, bundle)
            records.append(
                ExampleRecord(
                    id=f"{db_id}_{i}", source="bird_train", db_id=db_id, db_path=db_path,
                    question=q, evidence="hint text", sql=sql,
                    gold_tables=g_tbls, gold_columns=g_cols,
                )
            )
    return records


@pytest.fixture()
def training_setup(tmp_path: Path, shop_db: Path):
    db_warehouse = create_sqlite(tmp_path / "db_warehouse" / "db_warehouse.sqlite", WAREHOUSE_DDL)
    db_paths = {"shop": shop_db, "warehouse": db_warehouse}
    caches = build_db_caches(db_paths, cache_dir=tmp_path / "schema_caches")
    return _make_records(db_paths, caches), caches


def test_execute_sqlite_readonly_and_results_equivalence(shop_db: Path) -> None:
    ok, rows, ms, msg = execute_sqlite_readonly(shop_db, "SELECT name FROM customers ORDER BY id")
    assert ok and rows == [("Alice",), ("Bob",)] and ms >= 0

    ok_err, rows_err, _, msg_err = execute_sqlite_readonly(shop_db, "SELECT * FROM missing_table")
    assert not ok_err and rows_err is None and msg_err

    # Read-only connection rejects writes outright
    ok_w, _, _, msg_w = execute_sqlite_readonly(shop_db, "DELETE FROM customers")
    assert not ok_w and "readonly" in msg_w.lower()

    # Unordered result equivalence (no ORDER BY in gold)
    assert results_equivalent("SELECT name FROM customers", [("Alice",), ("Bob",)], [("Bob",), ("Alice",)])
    # Ordered equivalence requires exact ordering
    assert not results_equivalent(
        "SELECT name FROM customers ORDER BY name", [("Alice",), ("Bob",)], [("Bob",), ("Alice",)]
    )
    # Floats are compared at 4-decimal precision
    assert results_equivalent("SELECT amount FROM orders", [(120.5,)], [(120.50001,)])


def test_evaluator_metrics(shop_db: Path, shop_bundle) -> None:
    g_tbls, g_cols = extract_gold_schema_targets(
        "SELECT COUNT(*) FROM tickets WHERE status = 'open'", shop_bundle
    )
    records = [
        ExampleRecord(id="correct", source="t", db_id="shop", db_path=shop_db,
                      question="How many open tickets for Alice?", sql="SELECT COUNT(*) FROM tickets WHERE status = 'open'",
                      gold_tables=g_tbls, gold_columns=g_cols),
        ExampleRecord(id="wrong", source="t", db_id="shop", db_path=shop_db,
                      question="Total amount", sql="SELECT SUM(amount) FROM orders",
                      gold_tables=["orders"], gold_columns=["orders.amount"]),
        ExampleRecord(id="abstain", source="t", db_id="shop", db_path=shop_db,
                      question="Ghost question", sql="SELECT COUNT(*) FROM tickets",
                      gold_tables=["tickets"], gold_columns=["tickets.id"]),
    ]

    def predict_fn(rec: ExampleRecord) -> dict:
        if rec.id == "correct":
            return {"sql": rec.sql, "abstained": False, "confidence": 0.9, "linked_tables": rec.gold_tables}
        if rec.id == "wrong":
            return {"sql": "SELECT 1", "abstained": False, "confidence": 0.6, "linked_tables": []}
        return {"sql": None, "abstained": True, "confidence": 0.2, "linked_tables": []}

    metrics = NL2SQLEvaluator().evaluate(records, predict_fn, dataset_name="unit")
    assert metrics.total_examples == 3
    assert metrics.execution_accuracy == round(1 / 3, 4)
    assert metrics.exact_match == round(1 / 3, 4)
    assert metrics.executable_rate == round(2 / 3, 4)  # wrong-but-valid SQL still executes
    assert metrics.abstention_rate == round(1 / 3, 4)
    assert metrics.selective_execution_accuracy == round(1 / 2, 4)
    assert metrics.verifier_auroc == 1.0
    assert metrics.schema_table_recall > 0.0
    assert metrics.p50_latency_ms >= 0 and metrics.p95_latency_ms >= metrics.p50_latency_ms
    assert metrics.throughput_qps > 0


def test_checkpoint_manager_atomic_prune_and_best(tmp_path: Path) -> None:
    from nl2sql.utils.repro import set_seed

    set_seed(3)
    model = torch.nn.Linear(3, 1)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    mgr = CheckpointManager(tmp_path / "run", keep_last_k=2)

    for step in (1, 2, 3):
        with torch.no_grad():
            model.weight.add_(0.1)
        mgr.save("parser", model, opt, None, None, epoch=step, global_step=step * 5,
                 best_metric=float(step), config_dict={"a": 1}, metrics_history=[], is_best=(step == 3))

    stage_dir = tmp_path / "run" / "checkpoints" / "parser"
    remaining = sorted(d.name for d in stage_dir.iterdir() if d.name.startswith("step_"))
    assert remaining == ["step_0000010", "step_0000015"]  # oldest pruned
    assert (stage_dir / "best").exists()
    # "best" mirrors the newest checkpoint (highest best_metric)
    best_state = torch.load(stage_dir / "best" / "trainer_state.pt", map_location="cpu", weights_only=False)
    assert best_state["best_metric"] == 3.0
    # meta.json mirrors the payload
    meta = json.loads((stage_dir / "best" / "meta.json").read_text())
    assert meta["global_step"] == 15
    # explicit resume path resolution
    assert mgr.resolve_resume_path("parser", str(stage_dir / "step_0000015")) == stage_dir / "step_0000015"
    assert mgr.resolve_resume_path("parser", "auto") == stage_dir / "step_0000015"
    assert mgr.resolve_resume_path("parser", "/nonexistent/path") is None


def test_requested_cuda_is_checked_before_training(engine_config, monkeypatch):
    engine_config.training.device = "cuda"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA was requested"):
        NL2SQLTrainer(engine_config)

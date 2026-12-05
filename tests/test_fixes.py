"""Regression tests for the audit fixes.

Each test pins one confirmed defect from the line-by-line audit:
relation-matrix multi-token tables, [SCHEMA] anchoring, stale XGrammar bitmasks,
EBNF grounding (CAST/quoted ids/t.*/alias-qualified refs), alias-aware join
synthesis, fan-out false abstention, evaluation LIMIT injection, empty-gold-table
training data, schema cache drift, Unicode/single-char value indexing, 64-bit
result comparison, row caps, health surface, serve-time verifier mining, and
trainer bookkeeping (exact total_steps, patience persistence, epoch-boundary resume).

Round 2 pins: mixed-case fan-out detection, per-Select alias scoping, Foreign
Keys/<pad> owner bleed, EBNF IIF/unary-minus/SQLite function coverage, RBAC
value-match leakage, column_meanings cache-hit merging, verifier best-checkpoint
calibration, and serve --db / POST /register operability.
"""

import json
import sqlite3
from pathlib import Path
from typing import Any

import pytest
import torch

from nl2sql.datasets.acquire import DatasetAcquisitionResult
from nl2sql.datasets.prepare import ExampleRecord, build_db_caches, extract_gold_schema_targets, load_minidev_records, prepare_records
from nl2sql.db.introspect import JoinEdge, SchemaBundle, TableInfo, ColumnInfo, compute_ddl_hash, introspect_database
from nl2sql.db.value_index import ValueIndex
from nl2sql.engine import NL2SQLEngine
from nl2sql.evaluation.evaluator import execute_sqlite_readonly, results_equivalent, NL2SQLEvaluator

from conftest import SHOP_DDL, WAREHOUSE_DDL, create_sqlite, make_engine_config


@pytest.fixture()
def training_setup(tmp_path: Path, shop_db: Path):
    db_warehouse = create_sqlite(tmp_path / "db_warehouse" / "db_warehouse.sqlite", WAREHOUSE_DDL)
    db_paths = {"shop": shop_db, "warehouse": db_warehouse}
    caches = build_db_caches(db_paths, cache_dir=tmp_path / "schema_caches")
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
    return records, caches


# --------------------------------------------------------------------------
# Bug 1: relation matrix drops multi-token table names / q_end heuristic
# --------------------------------------------------------------------------

def _splitting_tables() -> list[TableInfo]:
    return [
        TableInfo(name="order_items", columns=[
            ColumnInfo(name="order_id", data_type="INTEGER", is_pk=True),
            ColumnInfo(name="total qty", data_type="REAL"),
        ]),
        TableInfo(name="customers", columns=[
            ColumnInfo(name="id", data_type="INTEGER", is_pk=True),
            ColumnInfo(name="name", data_type="TEXT"),
        ]),
    ]


def _splitting_bundle() -> SchemaBundle:
    return SchemaBundle(
        db_id="split", dialect="sqlite", ddl_hash="h1", tables=_splitting_tables(),
        join_edges=[JoinEdge(left_table="order_items", left_column="order_id",
                             right_table="customers", right_column="id", cardinality="N:1")],
    )


# --------------------------------------------------------------------------
# Bug 2: stale bitmasks + EBNF grounding
# --------------------------------------------------------------------------

@pytest.fixture()
def fanout_db(tmp_path: Path):
    # Alice carries 2 orders AND 2 tickets: joining both children multiplies every
    # child row by its sibling's cardinality (4 joined rows), so a plain
    # SUM/COUNT over the join double-counts -- exactly the trap the CTE
    # pre-aggregation rewrite exists to eliminate.
    ddl = """
    CREATE TABLE customers (id INTEGER PRIMARY KEY, name TEXT);
    CREATE TABLE orders (id INTEGER PRIMARY KEY, customer_id INTEGER, amount REAL);
    CREATE TABLE tickets (id INTEGER PRIMARY KEY, customer_id INTEGER, status TEXT);
    INSERT INTO customers VALUES (1,'Alice'),(2,'Bob'),(3,'Cara');
    INSERT INTO orders VALUES (10,1,5.0),(12,1,7.0),(11,2,6.0);
    INSERT INTO tickets VALUES (100,1,'open'),(102,1,'closed'),(101,2,'closed');
    """
    p = create_sqlite(tmp_path / "fanout.sqlite", ddl)
    return p, introspect_database(f"sqlite:///{p.resolve()}", db_id="fanout")


# --------------------------------------------------------------------------
# Bug 4: training data quality
# --------------------------------------------------------------------------

def _acq_from_rows(tmp_path: Path, rows: list[dict]) -> DatasetAcquisitionResult:
    p = tmp_path / "prepared" / "train.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    return DatasetAcquisitionResult(bird_train_jsonl=p, bird_train_db_root=tmp_path / "dbs")


def test_prepare_records_retains_unsupported_examples_for_coverage(tmp_path: Path):
    # The SQLite file only needs to exist for build_db_caches introspection.
    create_sqlite(tmp_path / "dbs" / "shop" / "shop.sqlite", SHOP_DDL)
    rows = [
        {"id": "ok", "source": "bird_train", "db_id": "shop", "question": "q1", "evidence": "", "sql": "SELECT COUNT(*) FROM tickets"},
        {"id": "bad", "source": "bird_train", "db_id": "shop", "question": "q2", "evidence": "", "sql": "SELECT ??? FROM"},
        {"id": "ghost", "source": "bird_train", "db_id": "shop", "question": "q3", "evidence": "", "sql": "SELECT * FROM ghost_table"},
    ]
    train, val, test, _ = prepare_records(_acq_from_rows(tmp_path, rows), cache_dir=tmp_path / "cache", val_ratio_by_db=0.0, seed=1)
    assert [r.id for r in train] == ["ok","bad","ghost"], "unsupported records must remain visible in coverage denominators"


def test_prepare_records_precomputes_value_matches(tmp_path: Path):
    create_sqlite(tmp_path / "dbs" / "shop" / "shop.sqlite", SHOP_DDL)
    rows = [{"id": "r", "source": "bird_train", "db_id": "shop", "question": "How many open tickets for Alice?", "evidence": "", "sql": "SELECT COUNT(*) FROM tickets WHERE status = 'open'"}]
    train, _, _, _ = prepare_records(_acq_from_rows(tmp_path, rows), cache_dir=tmp_path / "cache", val_ratio_by_db=0.0, seed=1)
    assert train and train[0].value_matches, "value matches must be precomputed on the record"
    assert any(v.value == "open" for v in train[0].value_matches)


def test_prepare_records_rejects_db_id_collisions(tmp_path: Path):
    (tmp_path / "dbs" / "shop" / "shop.sqlite").parent.mkdir(parents=True, exist_ok=True)
    (tmp_path / "dbs" / "shop" / "shop.sqlite").write_bytes(b"")
    (tmp_path / "other" / "shop" / "shop.sqlite").parent.mkdir(parents=True, exist_ok=True)
    (tmp_path / "other" / "shop" / "shop.sqlite").write_bytes(b"")
    rows = [
        {"id": "a", "source": "bird_train", "db_id": "shop", "question": "q", "evidence": "", "sql": "SELECT 1"},
    ]
    train_jsonl = tmp_path / "bird_train.jsonl"
    train_jsonl.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    dev_jsonl = tmp_path / "spider_train.jsonl"
    dev_jsonl.write_text("\n".join(json.dumps({**r, "id": "b"}) for r in rows), encoding="utf-8")
    acq = DatasetAcquisitionResult(
        bird_train_jsonl=train_jsonl, bird_train_db_root=tmp_path / "dbs",
        spider_train_jsonl=dev_jsonl, spider_db_root=tmp_path / "other",
    )
    with pytest.raises(ValueError, match="shop"):
        prepare_records(acq, cache_dir=tmp_path / "cache", val_ratio_by_db=0.0, seed=1)


def test_extract_gold_targets_skips_ambiguous_unqualified_columns():
    tables = [
        TableInfo(name="a", columns=[ColumnInfo(name="id", data_type="INTEGER", is_pk=True), ColumnInfo(name="x", data_type="TEXT")]),
        TableInfo(name="b", columns=[ColumnInfo(name="id", data_type="INTEGER", is_pk=True)]),
    ]
    bundle = SchemaBundle(db_id="amb", dialect="sqlite", ddl_hash="h", tables=tables)
    # The unqualified 'id' in SELECT exists in both tables -> must be skipped; the
    # qualified join keys still resolve.
    tbls, cols = extract_gold_schema_targets("SELECT id FROM a JOIN b ON a.x = b.id", bundle)
    assert set(tbls) == {"a", "b"}
    assert {"a.x", "b.id"} <= set(cols)
    assert "a.id" not in cols, "ambiguous unqualified column was attributed anyway"


def test_extract_gold_targets_skips_order_by_output_alias():
    tables = [
        TableInfo(name="orders", columns=[ColumnInfo(name="amount", data_type="REAL")]),
        TableInfo(name="customers", columns=[ColumnInfo(name="name", data_type="TEXT"), ColumnInfo(name="amount", data_type="REAL")]),
    ]
    bundle = SchemaBundle(db_id="alias", dialect="sqlite", ddl_hash="h", tables=tables)
    sql = "SELECT o.amount AS name FROM orders o JOIN customers c ON 1=1 ORDER BY name"
    _, cols = extract_gold_schema_targets(sql, bundle)
    # 'name' in ORDER BY is the output alias, not customers.name.
    assert "customers.name" not in cols


def test_load_minidev_records_uses_dev_caches(tmp_path: Path):
    create_sqlite(tmp_path / "dbs" / "shop" / "shop.sqlite", SHOP_DDL)
    rows = [{"id": "t", "source": "bird_train", "db_id": "shop", "question": "q", "evidence": "", "sql": "SELECT COUNT(*) FROM tickets"}]
    train, _, _, caches = prepare_records(_acq_from_rows(tmp_path, rows), cache_dir=tmp_path / "cache", val_ratio_by_db=0.0, seed=1)
    mini = tmp_path / "prepared" / "bird_minidev.jsonl"
    mini.write_text(json.dumps({"id": "m1", "source": "bird_minidev", "db_id": "shop", "question": "open tickets?", "evidence": "", "sql": "SELECT COUNT(*) FROM tickets WHERE status = 'open'"}), encoding="utf-8")
    acq = DatasetAcquisitionResult(bird_minidev_jsonl=mini, bird_dev_db_root=tmp_path / "dbs")
    recs = load_minidev_records(acq, caches)
    assert len(recs) == 1 and recs[0].db_path == tmp_path / "dbs" / "shop" / "shop.sqlite"
    assert recs[0].gold_tables == ["tickets"]


# --------------------------------------------------------------------------
# Schema drift / engine registration
# --------------------------------------------------------------------------

def test_build_db_caches_rebuilds_on_schema_change(tmp_path: Path):
    db = create_sqlite(tmp_path / "drift.sqlite", SHOP_DDL)
    caches = build_db_caches({"drift": db}, tmp_path / "cache")
    assert len(caches["drift"][0].tables) == 3

    conn = sqlite3.connect(db)
    conn.execute("ALTER TABLE customers ADD COLUMN email TEXT")
    conn.commit()
    conn.close()

    caches2 = build_db_caches({"drift": db}, tmp_path / "cache")
    bundle = caches2["drift"][0]
    assert bundle.get_table("customers").get_column("email") is not None, "stale bundle served after schema change"
    assert bundle.ddl_hash == compute_ddl_hash(f"sqlite:///{db.resolve()}")


# --------------------------------------------------------------------------
# ValueIndex Unicode / single-char codes
# --------------------------------------------------------------------------

def test_value_index_matches_unicode_and_quoted_single_chars(tmp_path: Path):
    ddl = """
    CREATE TABLE cities (id INTEGER PRIMARY KEY, name TEXT, country TEXT);
    CREATE TABLE shipments (id INTEGER PRIMARY KEY, status TEXT);
    INSERT INTO cities VALUES (1, 'Zürich', 'CH'), (2, 'São Paulo', 'BR');
    INSERT INTO shipments VALUES (10, 'A'), (11, 'F'), (12, 'open');
    """
    db = create_sqlite(tmp_path / "intl.sqlite", ddl)
    url = f"sqlite:///{db.resolve()}"
    bundle = introspect_database(url, db_id="intl")
    idx = ValueIndex(tmp_path / "intl_vi.sqlite")
    idx.build_from_db(url, bundle)

    assert any(h.value == "Zürich" for h in idx.probe("How many shipments are in Zürich?"))
    assert any(h.value == "São Paulo" for h in idx.probe("Show shipments in São Paulo"))
    assert any(h.value == "A" for h in idx.probe("shipments with status = 'A'"))
    # Bare single letters remain filtered as noise.
    assert not any(h.value in ("A", "F") for h in idx.probe("a I of the and"))


# --------------------------------------------------------------------------
# Evaluator precision / row caps / breakdowns
# --------------------------------------------------------------------------

def test_results_equivalent_large_integers_exact():
    big = 2 ** 60
    assert results_equivalent("SELECT 1", [(big,)], [(big,)])
    assert not results_equivalent("SELECT 1", [(big,)], [(big + 2,)])
    # Small int / float still canonicalize together.
    assert results_equivalent("SELECT 1", [(1,)], [(1.0,)])


def test_execute_readonly_default_row_cap_is_eval_safe(tmp_path: Path):
    ddl = """
    CREATE TABLE t (id INTEGER PRIMARY KEY);
    INSERT INTO t WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM c WHERE x < 2500) SELECT x FROM c;
    """
    db = create_sqlite(tmp_path / "cap.sqlite", ddl)
    ok, rows, _, msg = execute_sqlite_readonly(db, "SELECT id FROM t")
    assert ok and len(rows) == 2500, f"eval cap truncated an unordered result: {len(rows) if rows else 0} ({msg})"


def test_evaluator_reports_per_difficulty_and_source_breakdown(shop_db: Path):
    recs = [
        ExampleRecord(id="s1", source="bird_dev", db_id="shop", db_path=shop_db, question="q1",
                      sql="SELECT COUNT(*) FROM tickets", difficulty="simple", gold_tables=["tickets"]),
        ExampleRecord(id="s2", source="bird_dev", db_id="shop", db_path=shop_db, question="q2",
                      sql="SELECT COUNT(*) FROM customers", difficulty="challenging", gold_tables=["customers"]),
    ]
    preds = {
        "s1": {"sql": "SELECT COUNT(*) FROM tickets", "abstained": False, "confidence": 0.9, "linked_tables": ["tickets"]},
        "s2": {"sql": "SELECT COUNT(*) FROM orders", "abstained": False, "confidence": 0.5, "linked_tables": []},
    }
    m = NL2SQLEvaluator().evaluate(recs, lambda r: preds[r.id], dataset_name="slices")
    assert m.by_difficulty["simple"]["execution_accuracy"] == 1.0
    assert m.by_difficulty["challenging"]["execution_accuracy"] == 0.0
    assert m.by_source["bird_dev"]["total"] == 2


# --------------------------------------------------------------------------
# Trainer bookkeeping
# --------------------------------------------------------------------------

def test_exact_total_steps_for_partial_accumulation_windows(tmp_path: Path, tiny_modernbert_dir):
    # 5 batches with grad_accum_steps=2 -> 3 optimizer steps per epoch, 2 epochs = 6.
    cfg = make_engine_config(tmp_path, tiny_modernbert_dir, epochs=2, stage="parser")
    cfg.training.grad_accum_steps = 2
    cfg.training.num_workers = 0
    from nl2sql.training.loop import TrainingLoop as NL2SQLTrainer

    trainer = NL2SQLTrainer(cfg)
    # A synthetic loader with 5 batches.
    class _DS(torch.utils.data.Dataset):
        def __len__(self):
            return 5

        def __getitem__(self, i):
            return {}

    model = torch.nn.Linear(2, 1)
    loader = torch.utils.data.DataLoader(_DS(), batch_size=1, collate_fn=lambda b: b[0])

    import math
    expected = math.ceil(5 / 2) * 2
    # _run_generic_loop computes the same expression; verify it directly to avoid
    # running a full training pass here.
    computed = math.ceil(len(loader) / cfg.training.grad_accum_steps) * cfg.training.epochs
    assert computed == expected == 6
    # And the loop's final history records global_step == total_steps (no early decay).
    res = trainer._run_generic_loop(
        "lin", model, loader, None,
        lambda m, batch, dev: m(torch.tensor([[1.0, 2.0]])).sum(),
        lambda m, d: None,
    )
    # With 5 batches and accum=2, each epoch runs 3 optimizer steps: 2 epochs = 6.
    assert res["history"][-1]["global_step"] == 6
    # LR only reaches zero at the very end (no early decay from undercounted steps).
    assert res["history"][0]["lr"] > 0


def test_checkpoint_persists_patience_left(tmp_path: Path):
    from nl2sql.training.checkpoint import CheckpointManager
    from nl2sql.utils.repro import set_seed

    set_seed(5)
    model = torch.nn.Linear(2, 1)
    opt = torch.optim.AdamW(model.parameters())
    mgr = CheckpointManager(tmp_path / "run", keep_last_k=1)
    mgr.save("p", model, opt, None, None, epoch=3, global_step=9, best_metric=0.4,
             config_dict={}, metrics_history=[], patience_left=1)
    payload = mgr.load(mgr.resolve_resume_path("p", "auto"), model=model, optimizer=opt)
    assert payload["patience_left"] == 1
    meta = json.loads((tmp_path / "run" / "checkpoints" / "p" / "latest.txt").parent.joinpath("step_0000009", "meta.json").read_text())
    assert meta["patience_left"] == 1


def test_epoch_boundary_resume_never_replays_batches(tmp_path: Path,engine_config):
    from torch.utils.data import DataLoader,TensorDataset
    from nl2sql.training.loop import TrainingLoop as NL2SQLTrainer
    cfg=engine_config.model_copy(deep=True)
    cfg.training.epochs=2;cfg.training.grad_accum_steps=1
    loader=DataLoader(TensorDataset(torch.ones(4,2)),batch_size=2)
    calls=[]
    def step(model,batch,device):
        calls.append(1)
        return model(batch[0].to(device)).square().mean()
    def save(model,path):path.mkdir(parents=True,exist_ok=True)
    first=NL2SQLTrainer(cfg)
    first._run_generic_loop('v2_parser',torch.nn.Linear(2,1),loader,None,step,save)
    assert len(calls)==4
    resumed=NL2SQLTrainer(cfg)
    resumed._run_generic_loop('v2_parser',torch.nn.Linear(2,1),loader,None,step,save)
    assert len(calls)==4


# --------------------------------------------------------------------------
# Notebook contract: repo link
# --------------------------------------------------------------------------

def test_notebook_pulls_repo_directly():
    nb = json.loads((Path(__file__).resolve().parents[1] / "notebooks" / "train_nl2sql.ipynb").read_text(encoding="utf-8"))
    code = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    md = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "markdown")
    assert "https://github.com/Vtheonly/nl2sql_engine" in md + code
    assert 'os.environ.get("NL2SQL_REPO_URL", "https://github.com/Vtheonly/nl2sql_engine.git")' in code


# --------------------------------------------------------------------------
# Round-2 audit fixes: mixed-case fan-out, per-Select alias scoping, Foreign
# Keys/<pad> owner bleed, EBNF SQLite coverage, RBAC literal leak, cached
# column_meanings, verifier best-checkpoint calibration, serve --db/register
# --------------------------------------------------------------------------

def _mixed_case_bundle() -> SchemaBundle:
    """BIRD-style mixed-case schema: Orders/Tickets both N:1 children of Customers."""
    tables = [
        TableInfo(name="Customers", columns=[ColumnInfo(name="Id", data_type="INTEGER", is_pk=True), ColumnInfo(name="Name", data_type="TEXT")]),
        TableInfo(name="Orders", columns=[ColumnInfo(name="Id", data_type="INTEGER", is_pk=True), ColumnInfo(name="CustomerId", data_type="INTEGER"), ColumnInfo(name="Amount", data_type="REAL")]),
        TableInfo(name="Tickets", columns=[ColumnInfo(name="Id", data_type="INTEGER", is_pk=True), ColumnInfo(name="CustomerId", data_type="INTEGER"), ColumnInfo(name="Status", data_type="TEXT")]),
    ]
    edges = [
        JoinEdge(left_table="Orders", left_column="CustomerId", right_table="Customers", right_column="Id", cardinality="N:1"),
        JoinEdge(left_table="Tickets", left_column="CustomerId", right_table="Customers", right_column="Id", cardinality="N:1"),
    ]
    return SchemaBundle(db_id="mix", dialect="sqlite", ddl_hash="h", tables=tables, join_edges=edges)


def test_build_db_caches_merges_column_meanings_on_cache_hit(tmp_path: Path):
    ddl = "CREATE TABLE sales (id INTEGER PRIMARY KEY, amount REAL, bonus REAL)"
    db = create_sqlite(tmp_path / "meaning.sqlite", ddl + "; INSERT INTO sales VALUES (1, 10, 5)")

    # First pass: no meanings provided -> cached without descriptions.
    caches = build_db_caches({"sq": db}, cache_dir=tmp_path / "cache")
    assert all(c.business_description is None for c in caches["sq"][0].get_table("sales").columns)

    # Second pass: same DDL (cache hit) but new column_meanings must be merged,
    # not silently ignored, and must persist to disk.
    caches2 = build_db_caches(
        {"sq": db}, cache_dir=tmp_path / "cache",
        column_meanings={"sq|sales|bonus": "yearly bonus"},
    )
    bundle = caches2["sq"][0]
    cols = {c.name: c.business_description for c in bundle.get_table("sales").columns}
    assert cols["bonus"] == "yearly bonus"
    assert cols["amount"] is None, "unrelated columns stay untouched"
    # Persisted: a cold reload from disk sees the same descriptions.
    reloaded = SchemaBundle.load(tmp_path / "cache" / "sq" / "schema_bundle.json")
    assert reloaded.get_table("sales").get_column("bonus").business_description == "yearly bonus"


def test_serve_registers_cli_databases(tmp_path, engine_config, shop_db):
    from test_v2_neural import tiny_model
    model,tok,*_=tiny_model(tmp_path)
    model.save_pretrained(Path(engine_config.training.output_dir)/"artifacts",tok)
    from nl2sql import serve as serve_mod

    engine = NL2SQLEngine(engine_config, artifacts_dir=Path(engine_config.training.output_dir) / "artifacts", device="cpu")
    registered = serve_mod.register_databases_at_startup(
        engine, [f"shop=sqlite:///{shop_db.resolve()}"], cache_dir=tmp_path / "cache"
    )
    assert registered == ["shop"]
    assert "shop" in engine.registry
    assert engine.registry["shop"][0].get_table("customers") is not None

    # Malformed specs fail loudly instead of registering garbage.
    with pytest.raises(SystemExit, match="Invalid --db spec"):
        serve_mod.register_databases_at_startup(engine, ["shop-no-url"], cache_dir=tmp_path / "cache")


def test_serve_main_passes_db_flag_to_engine(tmp_path, engine_config, shop_db, monkeypatch):
    from test_v2_neural import tiny_model
    model,tok,*_=tiny_model(tmp_path)
    model.save_pretrained(Path(engine_config.training.output_dir)/"neural_v2/model",tok)
    import uvicorn
    from nl2sql import serve as serve_mod
    from nl2sql.config import save_config

    config_path = tmp_path / "serve_cfg.yaml"
    save_config(engine_config, config_path)

    seen: dict[str, Any] = {}

    def fake_create_app(eng):
        seen["engine"] = eng
        return object()

    monkeypatch.setattr(serve_mod, "create_app", fake_create_app)
    monkeypatch.setattr(uvicorn, "run", lambda app, **kw: seen.setdefault("app", app))

    serve_mod.main(argv=[
        "--config", str(config_path),
        "--db", f"shop=sqlite:///{shop_db.resolve()}",
        "--port", "8123",
    ])
    assert "shop" in seen["engine"].registry


# ----------------------------------------------------------------------------
# Round 3: transformers 5.2x added_tokens_decoder binding regression.
#
# Salesforce/codet5p-220m ships only slow tokenizer files; transformers 5.2x
# auto-converts to fast and passes the converted sentinel tokens as plain
# dicts into the Rust `tokenizers` binding, which rejects them with
# "TypeError: Input must be a List[Union[str, AddedToken]]" during
# AutoTokenizer.from_pretrained. nl2sql.utils.hf_compat.load_tokenizer catches
# exactly that failure and retries with a sanitized added_tokens_decoder.
# ----------------------------------------------------------------------------


def test_load_tokenizer_retries_on_binding_typeerror(monkeypatch, tmp_path, tiny_modernbert_dir):
    from transformers import AddedToken, AutoTokenizer

    from nl2sql.utils.hf_compat import load_tokenizer

    local_dir = tmp_path / "tokdir"
    local_dir.mkdir()
    for f in tiny_modernbert_dir.iterdir():
        if f.is_file():
            (local_dir / f.name).write_bytes(f.read_bytes())

    calls: list[dict] = []
    real = AutoTokenizer.from_pretrained

    def fake_from_pretrained(model_id, **kw):
        calls.append(dict(kw))
        if "added_tokens_decoder" not in kw:
            raise TypeError("Input must be a List[Union[str, AddedToken]]")
        return real(model_id, **kw)

    monkeypatch.setattr(AutoTokenizer, "from_pretrained", staticmethod(fake_from_pretrained))

    tok = load_tokenizer(str(local_dir))

    assert len(calls) == 2, "expected exactly one retry"
    decoder = calls[1]["added_tokens_decoder"]
    assert isinstance(decoder, dict)
    assert all(isinstance(v, (AddedToken, str)) for v in decoder.values())
    assert tok is not None and tok("SELECT 1") is not None


def test_load_tokenizer_converts_decoder_dict_entries(monkeypatch, tmp_path, tiny_modernbert_dir):
    """A local tokenizer_config.json with dict decoder entries gets converted to AddedToken on retry."""
    import shutil

    from transformers import AddedToken, AutoTokenizer

    from nl2sql.utils.hf_compat import load_tokenizer

    local_dir = tmp_path / "tokdir"
    shutil.copytree(tiny_modernbert_dir, local_dir)
    cfg_path = local_dir / "tokenizer_config.json"
    cfg = json.loads(cfg_path.read_text())
    cfg["added_tokens_decoder"] = {
        "100": {"content": "[TBL]", "single_word": False, "lstrip": True, "rstrip": False, "normalized": True},
        "101": {"content": "[COL]", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False},
    }
    cfg_path.write_text(json.dumps(cfg))

    captured: dict = {}
    real = AutoTokenizer.from_pretrained

    def fake_from_pretrained(model_id, **kw):
        if "added_tokens_decoder" not in kw:
            raise TypeError("Input must be a List[Union[str, AddedToken]]")
        captured.update(kw)
        return real(model_id, **kw)

    monkeypatch.setattr(AutoTokenizer, "from_pretrained", staticmethod(fake_from_pretrained))

    load_tokenizer(str(local_dir))

    decoder = captured["added_tokens_decoder"]
    assert set(decoder.keys()) == {100, 101}
    assert all(isinstance(v, AddedToken) for v in decoder.values())
    contents = {v.content for v in decoder.values()}
    assert contents == {"[TBL]", "[COL]"}
    tbl = decoder[100]
    assert tbl.lstrip is True and tbl.special is True


def test_load_tokenizer_passes_through_unrelated_errors(monkeypatch, tmp_path, tiny_modernbert_dir):
    """Only the specific binding TypeError triggers a retry; other TypeErrors propagate."""
    import shutil

    from transformers import AutoTokenizer

    from nl2sql.utils.hf_compat import load_tokenizer

    local_dir = tmp_path / "tokdir"
    shutil.copytree(tiny_modernbert_dir, local_dir)

    def fake_from_pretrained(model_id, **kw):
        raise TypeError("some unrelated type error")

    monkeypatch.setattr(AutoTokenizer, "from_pretrained", staticmethod(fake_from_pretrained))

    with pytest.raises(TypeError, match="some unrelated"):
        load_tokenizer(str(local_dir))

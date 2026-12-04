# nl2sql_engine

Cross-database, compact neuro-symbolic NL2SQL engine: BIRD/Spider-trained schema
retrieval, schema linking, structured query-plan selection, verification, and
safe read-only execution — all behind one orchestration facade.

**Repository:** https://github.com/Vtheonly/nl2sql_engine

See [the architecture and supported SQL shapes](docs/architecture.md).

## Quickstart

```bash
pip install -e ".[dev]"
pytest -q                              # full suite runs offline on tiny models
```

### Train / evaluate (notebook or code)

The notebook clones this repository directly and drives the public pipeline:

```python
from nl2sql.pipeline import NL2SQLPipeline

pipeline = NL2SQLPipeline.from_config_file("configs/default_train.yaml", overrides={
    "training": {"stage": "all", "epochs": 5, "device": "cuda", "output_dir": "./workspace/runs/structured"},
})
pipeline.prepare_data()          # downloads BIRD (train/dev/mini-dev) + builds caches
pipeline.train()                 # embedder -> linker -> parser -> verifier
pipeline.evaluate(split="test")  # also: "val", "minidev"
pipeline.push_artifacts()        # optional HuggingFace upload
```

See [`notebooks/train_nl2sql.ipynb`](notebooks/train_nl2sql.ipynb) for the
end-to-end Colab/Kaggle orchestrator.

### Serve

```bash
# Register databases directly from the CLI (repeatable) so /query works out of the box:
python -m nl2sql.serve --config configs/default_train.yaml --port 8000 \
    --db shop=sqlite:///shop.sqlite --db hr=sqlite:///hr.sqlite
# or: nl2sql-serve --db shop=sqlite:///shop.sqlite
```

Endpoints: `GET /health` (models loaded, registered DBs), `POST /register`
(`db_id`, `connection_url`, optional `cache_dir`/`column_meanings`/`example_queries`)
and `POST /query` (`db_id`, `question`, `evidence`, `allowed_tables`, `execute`,
`default_limit`).

```python
from nl2sql.engine import NL2SQLEngine, create_app

engine = NL2SQLEngine(cfg, artifacts_dir="./workspace/runs/exp01/artifacts")
engine.register_database("my_db", "sqlite:///my.db", cache_dir="./cache",
                          column_meanings={"my_db|t|c": "..."},
                          example_queries=[{"question": "...", "sql": "SELECT ..."}])
app = create_app(engine)
```

### Checkpointing & resume

A checkpoint records the epoch, consumed batches, RNG state, optimizer state and learning-rate schedule. A mid-epoch resume skips the batches already consumed. The latest pointer is relative to the stage directory so a downloaded run can resume in a different location. Start a new output directory when migrating from decoder weights.

## Testing

The suite runs offline using local SQLite fixtures, a tiny encoder and the structured parser.

```bash
pytest -q                 # everything
pytest tests/test_core.py -q
```

## Layout

```
docs/architecture.md         # model roles, coverage and benchmark protocol
configs/default_train.yaml   # engine + training configuration
notebooks/train_nl2sql.ipynb # thin orchestrator (no implementation logic)
src/nl2sql/                  # all implementation code
tests/                       # unit + heavy regression suites
```

## Experimental neural compositional V2

V2 is available on `work/neural-compositional-v2` alongside the preserved V1 baseline.
It uses one shared encoder, a relational schema graph, cross-attention, learned
fusion, dynamic pointers and expression-production decoding. The existing Colab
notebook selects V1/V2 and individual training stages. See
[usage](docs/neural-v2-usage.md), [task registry](docs/neural-v2-tasks.md), and
[measured verification](docs/neural-v2-verification.md). Complex SQL compiler tests
do not establish learned held-out accuracy; V2 remains experimental.

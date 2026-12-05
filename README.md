# NL2SQL Engine — V2

V2 is the single supported implementation. The notebook, Python pipeline,
training commands and authenticated API all use the same shared-encoder neural
parser. `main` is the canonical branch. Earlier implementations remain in Git
history; there is no V1 runtime, template-classifier fallback or architecture switch.

The model learns schema retrieval, language/schema representations, relational
messages, cross-attention, feature fusion, value grounding, structural actions,
semantic verification and confidence. Identifiers are selected from the supplied
schema. It predicts typed query-tree actions rather than unrestricted SQL text.
SQL parsing, scope validation, quoting, permissions, execution and resource limits
remain deterministic. No general-purpose LLM or external LLM API is used.

Passing implementation tests is not proof of trained query accuracy. The current
small real-data smoke has not demonstrated useful held-out accuracy. See the
[verification report](docs/canonical-v2-verification.md) and
[remaining work](docs/neural-v2-tasks.md).

## Install and train

```bash
pip install -e '.[dev]'
# Private HF persistence is enabled by default; HF_TOKEN comes from Secrets/env.
python scripts/train_colab.py --mode full --components all --epochs 3 \
  --repo-id YOUR_NAME/YOUR_PRIVATE_DATASET_REPO --work-dir /content/nl2sql-work

# Explicit local-only CPU smoke on real Spider data with a compact encoder.
python scripts/train_colab.py --mode cpu_debug --components all --epochs 1 \
  --encoder prajjwal1/bert-tiny --max-samples 16 --local-only

# Same implementation; select a later stage or an operation independently.
nl2sql-train --mode full --components verifier --epochs 3 --repo-id YOUR_NAME/YOUR_PRIVATE_DATASET_REPO
nl2sql-train --operation evaluate --mode cpu_debug --local-only
python scripts/train_v2_smoke.py --steps 200
```

[Open the training notebook](notebooks/train_nl2sql.ipynb).
Keep the existing work directory, run name and HF repository to preserve compatible
raw data, schema/value caches and processed records. V2 checkpoints stay in the
existing `neural_v2` artifact layout. Compatible legacy encoders can initialize V2;
legacy SQL classifiers cannot be loaded. No Google Drive storage is used.

## Serve

```bash
export NL2SQL_API_TOKEN='YOUR_SERVER_SECRET'
nl2sql-serve --artifacts PATH/neural_v2/model --schema PATH/schema_bundle.json
# Or register a live SQLite database server-side:
nl2sql-serve --artifacts PATH/neural_v2/model --db shop=sqlite:///shop.sqlite
```

`/register` accepts SchemaBundle JSON or a `{db_id, ddl, dialect}` object, without
retraining. `/register` and `/query` require Bearer authentication. Live connection
URLs are registered server-side and are not logged. Permissions filter schema and
indexed values before neural encoding, and are checked again during compilation.
The engine abstains when weights/calibration are missing, no valid candidate is
constructed, or the calibrated answering policy is infeasible.

[Usage](docs/neural-v2-usage.md) · [Architecture](docs/architecture.md) ·
[Task registry](docs/neural-v2-tasks.md) · [Verification](docs/canonical-v2-verification.md)

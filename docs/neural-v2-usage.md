# Experimental neural compositional V2

Use branch `work/neural-compositional-v2`. The existing notebook now exposes
`architecture` (`v1` or `v2`), `operation`, `components`, hardware mode and resume
settings. Keep the original work directory and private HF repository. V2 artifacts
are separate from V1; changing the parser does not invalidate raw data, schema
bundles or processed records.

```bash
# Offline proof: real neural optimization, greedy actions, execution and reload.
python scripts/train_v2_smoke.py --steps 160

# Real Spider CPU smoke with a compact pretrained encoder.
# Private storage is enabled by default and reads HF_TOKEN from Secrets/environment.
python scripts/train_v2.py --mode cpu_debug --components all --epochs 1 \
  --encoder prajjwal1/bert-tiny --repo-id YOUR_NAME/YOUR_PRIVATE_DATASET_REPO

# Explicit local-only mode is available for testing.
python scripts/train_v2.py --mode cpu_debug --components parser --local-only

# Full data/T4 configuration, resumable in the same existing workspace.
python scripts/train_v2.py --mode full --components parser --epochs 3 \
  --work-dir /content/nl2sql-work --repo-id YOUR_NAME/YOUR_PRIVATE_DATASET_REPO

# Independent later stages; compatible completed components are reused.
python scripts/train_v2.py --mode full --components verifier --epochs 3 \
  --work-dir /content/nl2sql-work --repo-id YOUR_NAME/YOUR_PRIVATE_DATASET_REPO
python scripts/train_v2.py --mode full --components calibration --epochs 3 \
  --work-dir /content/nl2sql-work --repo-id YOUR_NAME/YOUR_PRIVATE_DATASET_REPO

python scripts/train_v2.py --operation evaluate --mode cpu_debug --local-only
python scripts/train_v2.py --operation infer --model PATH/neural_v2/model \
  --schema PATH/schema_bundle.json --question 'Your question'
```

Changing the encoder/configuration requires the same settings on subsequent
commands. `--max-samples` limits each split for debugging; evaluation reports the
actual denominator. `--operation prepare` builds and audits structural labels.
A compatibility mismatch preserves files and requests a different run name rather
than deleting work. Epoch extension retains compatible optimizer state. No Google
Drive upload or mount is used.

`V2Engine.register_schema` accepts the existing SchemaBundle JSON without a database
connection or retraining. Server-side registrations may supply a local SQLite path,
authorized indexed values, and table/column restrictions. `create_v2_app` requires
`NL2SQL_API_TOKEN`; `/register` and `/query` require Bearer authentication. The
schema-only endpoint cannot overwrite existing server registrations or permission
policies. Only SQLite execution has been tested here; PostgreSQL/MySQL live-driver
validation remains pending. JSON registration is implemented; a public DDL-to-schema
registration endpoint remains pending.

The runtime requires parser and verifier training and fitted calibration. It returns
explicit abstention when those artifacts are missing, when no valid tree is built,
when the selective-risk policy rejects it, or when resource limits are exceeded.
No V1 parser or executable-query heuristic is used as a hidden fallback. Calibration
may fail if a tiny validation bank has only one outcome class; provide enough
correct/incorrect executable candidates on held-out training databases.

The action vocabulary contains expression productions, SQL field/control symbols
and typed primitive terminals. Physical identifiers come from the supplied schema;
values come from question spans and explicitly supplied indexed values. Alpha-renamed
SQL bindings are finite grammar symbols, not database-specific names. SQLGlot only
parses, qualifies and compiles structural decisions. It does not read questions.
No general-purpose language model or SQL-text generator is used.

See [task registry](neural-v2-tasks.md) for remaining acceptance work and
[verification report](neural-v2-verification.md) for actual measurements.

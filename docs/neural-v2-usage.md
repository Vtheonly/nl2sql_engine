# V2 usage

Use `main`. There is one supported architecture and one public pipeline.

```python
from nl2sql.colab import create_pipeline
pipeline = create_pipeline({
    "mode": "full", "components": "all", "epochs": 3,
    "work_dir": "/content/nl2sql-work", "run_name": "structured_v2",
    "repo_id": "YOUR_NAME/YOUR_PRIVATE_DATASET_REPO", "resume": True,
})
pipeline.prepare_data()
pipeline.train()
pipeline.evaluate(split="val", max_samples=100)
pipeline.push_artifacts()
```

HF_TOKEN is loaded from Colab Secrets or the process environment. No Drive mount,
Drive upload or public model-artifact upload is used. Raw dataset persistence is
opt-in and requires redistribution authority. Keep the same workspace/run/repo to
reuse compatible work. The established `<run>/neural_v2/model` and checkpoint layout
is preserved so consolidation does not discard training artifacts.

The existing notebook exposes `operation` (prepare/train/evaluate/infer),
`components` (parser/verifier/calibration/all), CPU debug/full-data modes, batching,
precision, resource monitoring and resume. It checks out `main`. The former V1
architecture selector is rejected. Legacy encoder configuration names migrate to
`models.encoder_model_id`; obsolete independent model settings are not serialized.

All CLI entry points delegate to `nl2sql.cli.main`:

```bash
python scripts/train_colab.py --mode cpu_debug --encoder prajjwal1/bert-tiny --components all --epochs 1 --local-only
python scripts/train_colab.py --operation prepare --mode cpu_debug --local-only
python scripts/train_colab.py --operation evaluate --mode cpu_debug --encoder prajjwal1/bert-tiny --local-only
python scripts/train_v2.py --operation infer --model PATH/neural_v2/model --schema PATH/schema_bundle.json --question 'Your question'
```

Keep matching encoder/run/data settings when resuming. `prepare` does not load an
encoder. Shared schema/value and processed-record caches are checksum-validated.
Unsupported examples remain in split/evaluation denominators and coverage reports. The default supplemental corpus adds 6 training and 2 validation examples; its 4 held-out examples are evaluated separately with `split="compositional"`. Use `--without-compositional-data` for an original-benchmark-only run.
Versioned structural labels occupy `preprocessing/v2/structural`; fixed inference
embeddings occupy `preprocessing/v2/embeddings`.

Both JSON and DDL schema-only registration require no database-specific retraining.
The authenticated API cannot replace an existing server registration or permission
policy. Server-side live SQLite registration is available; other dialects have
static SQL compilation but require driver-specific execution validation.

With no feasible calibrated answering policy, inference immediately abstains.
A completed training loop is not evidence that a model is ready to answer correctly.
See [verification](canonical-v2-verification.md) and [remaining work](neural-v2-tasks.md).

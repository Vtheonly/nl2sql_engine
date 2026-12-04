# Neural V2 verification — 2026-12-05

This is an experimental implementation, not completion of the full handoff's
quality acceptance criteria. V1 remains available. No claim is made that complex
or recursive SQL has been learned on held-out databases.

## Local regression and structural tests

- 338 tests passed locally (Python 3.12, CPU PyTorch 2.6.0, Transformers 4.57.3,
  SQLGlot 30.38.0). Three dependency deprecation warnings; no failures.
- Independent SQLite result oracles cover self-joins, nested and correlated
  subqueries, grouping/HAVING, multiple CTEs, recursive CTEs, UNION, windows,
  running totals and CASE. Structural action reconstruction uses the same grammar
  as teacher forcing and inference. These are compiler/IR tests, not trained
  held-out feature accuracy.
- Tests verify finite gradients through each intended module, parameter changes,
  exact save/load, CPU autocast, strict missing-weight abstention, authenticated
  registration/query endpoints, table/column policies, mixed-case grounding,
  recursive execution timeouts and row-resource bounds.
- A forced mid-epoch failure after a durable optimizer checkpoint resumes to the
  same model/buffers as uninterrupted training, tensor by tensor.
- Fault injection verifies pending-upload rediscovery without revisiting cache
  keys, byte/file batch bounds, destination-specific acknowledgements, persisted
  quota cooldown, batched actual HubStore serialization/restore against a fake
  server, and lost server acknowledgements without a duplicate commit.

## Actual neural CPU optimization

`scripts/train_v2_smoke.py --steps 160` optimizes a real one-layer BERT plus the
production V2 graph/attention/decoder modules. This model is initialized locally;
it is not a mocked encoder. One training example, 105,893 unique parameters.
Loss: **7.3756 -> 1.5680** in about **25.3 seconds**. Greedy decoding constructs
executable SQL returning the independently expected row, and reloaded weights
produce the same SQL. This proves optimization and execution on the training
example. It does not establish generalization.

## Actual pretrained Spider smoke

Dataset: pinned `xlangai/spider` revision
`0c350918f3f29ec754f1181c65cdce76cd6c133c`. Public pretrained encoder:
`prajjwal1/bert-tiny` (downloaded and exercised). Local-only storage for this test;
no HF_TOKEN was available. Existing acquired databases and processed caches were
reused throughout fixes; V2 labels occupied separate namespaces.

- 8 training and 8 validation records on disjoint database IDs.
- IR and grounded grammar-target coverage: **8/8 training, 8/8 validation**.
- **5,316,005 unique parameters**, including the **4,385,920-parameter shared
  encoder**. Per-module counts are emitted by `NeuralParser.parameter_report()`.
- One parser epoch, two optimizer steps: train loss **7.88750**, validation loss
  **7.28576**. This is a pipeline smoke run, not adequate training.
- Verifier bank: **35 training candidates (8 positive, 27 negative)** and
  **30 validation candidates**. Negative labels are checked by actual execution
  against gold results. One epoch, nine optimizer steps: train loss **1.23683**,
  validation loss **1.25998**.
- Temperature fit on the 30 validation candidates: **1.1910**; fitting-set Brier
  **0.1997**, ECE **0.0106**. These are not independent calibration-test metrics.
- The policy requiring 95% empirical accuracy with at least 20 answers was
  **infeasible**. The fitted threshold is **1.0**, so normal inference abstains.
  A small ECE does not demonstrate a useful verifier or useful query accuracy.
- Observed sampled process RSS approximately **634 MB** during parser training;
  this is sampled telemetry, not a certified peak-memory measurement.

Final held-out predictions and equal-sample V1 comparison are recorded in the
follow-up results below when completed. No accuracy improvement is implied by
successful training or passing tests.

## Environment and remaining gates

No CUDA device and no HF_TOKEN are available. T4 fp16/VRAM, full BIRD/Spider
training, live private-Hub upload/restore/quota recovery, broad compositional
and recursive generalization, independent verifier/calibration quality and
ablations remain unverified. CPU autocast is not a substitute for CUDA testing.

The existing serving entry point stays V1. V2 uses explicit resource bounds and
post-construction scope validation; adaptive large-schema expansion, complete
partial-tree type/scope masks and broad SQL/dialect coverage remain open. See
[task registry](neural-v2-tasks.md) for exact remaining scope.

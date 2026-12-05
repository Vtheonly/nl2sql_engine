# Canonical V2 verification — 2026-12-05

V2 is now the sole supported implementation and `main` is the canonical branch.
This records engineering verification and the limits of the current model evidence.

## Supported code paths and regression

- Public Python pipeline/engine, CLI, notebook and authenticated server all use V2.
- The V1 template classifier, standalone linker/verifier heads, heuristic retriever,
  inference fallback, alternate pipeline and semantic SQL repairs were removed.
- Shared acquisition, introspection, value-index, security, checkpoint, RNG and
  persistence tests remain. Tests specific to deleted V1 behavior were retired;
  their names/reasons are recorded in `verification/retired-v1-tests.json`, with
  historical source preserved in Git. Test counts are not directly comparable to
  the earlier V1+V2 suite.
- Local full regression: 243 passing tests with both Transformers 4.57.3 and
  5.20.2. Dependency deprecation warnings remain. CI repeats full checks on Python
  3.10 and 3.12, including actual neural optimization and SQL execution.
- Block attention matches full attention outputs and gradients. A 540-node schema
  keeps all nodes in neural memory. Explicit default bounds are 16,384 schema
  nodes, 65,536 candidates, 512 question tokens and 2,048 structural actions.
- Typed masks constrain child productions, active table bindings, same-named
  columns, CTE/derived outputs and correlated references. SQL execution oracles
  cover recursive CTEs, windows, nested scopes, self joins and set operations.
- Server policies filter unauthorized schema/value metadata before encoding and
  are enforced again during compilation. DDL/JSON registration, API authentication,
  invalid SQL, read-only execution, timeouts and result bounds are tested.
- Configured batching is honored. Partial microbatches accumulate gradients by
  actual example counts; a direct gradient oracle verifies the 3+2 example case.
  Interrupted training and epoch-boundary recovery are checked independently.
- Config-only pretrained sources fail instead of silently initializing randomly.
  `.bin`-only sources are supported; encoder tensor provenance is recorded.
  Compatible old encoder/V2 tensors transfer without reusing incompatible optimizer
  state or calibration. Source files, old checkpoints and caches remain preserved.

## Actual optimization and real-data smoke

The production neural components learned one example over 200 CPU optimization
steps, decoded executable SQL returning the independent expected row, and produced
the same SQL after save/load. Loss: **5.3406 -> 1.0999**, approximately **34.4s**.
This is a learning/serialization proof on a training example, not generalization.

The unified pipeline also ran actual pretrained `prajjwal1/bert-tiny` training:

| Item | Result |
|---|---:|
| Unique parameters | 5,316,005 |
| Grounded training targets | 14/14 |
| Grounded validation targets | 10/10 |
| Parser optimizer steps | 2 |
| Parser train / validation loss | 6.76934 / 5.64689 |
| Verifier candidates, train / validation | 156 / 49 |
| Verifier optimizer steps | 20 |
| Verifier train / validation loss | 1.18894 / 1.18486 |
| Validation execution accuracy | 0/10 |
| Spider development execution accuracy | 0/8 |
| Synthetic held-out execution accuracy | 0/4 |
| Abstention on those splits | 100% |

No useful accuracy has been demonstrated by this tiny one-epoch run. Its 95%
accuracy answering policy was infeasible, so inference abstains immediately.
Temperature/Brier/ECE are fitting-set measurements, not independent reliability
proof. Sampled training RSS was approximately 1.04 GB; T4 VRAM was not measured.
Raw metrics/provenance are in `verification/canonical-v2-cpu.json`.

The six supplemental database families cover organization, categories, bill of
materials, cyclic dependencies, family ancestry and bounded road traversal. Their
12 gold queries have independently computed Python result oracles and disjoint
train/validation/test database sets. All reconstruct through the typed grammar.
These establish verified supervision, not learned held-out recursive accuracy.

Existing benchmark schema/value caches were guarded with exceptions on any rebuild
during the real run. Only newly introduced synthetic databases could be introspected.
All compatible benchmark caches were reused successfully.

The wider 16-example benchmark smoke exposed six additional valid SQLite labels
using legacy double-quoted strings. Supervision now normalizes only unresolved,
unqualified quoted labels after scope checks and verifies original/normalized
results against SQLite. Raw records remain unchanged; predicted IR still rejects
unknown identifiers. All six now reconstruct and ground successfully; normalized
SQL also supplies verifier positives/mutations. Exact cases and execution proof:
`verification/canonical-sqlite-labels.json`. This is coverage, not learned accuracy.
See [current real-data CI runs](https://github.com/Vtheonly/nl2sql_engine/actions/workflows/train-cpu-smoke.yml).

## Deployment and branch gates

PR #1 merged all development history into main. Both superseded remote branches
were deleted successfully after the merged-code regression and optimization jobs
passed on Python 3.10 and 3.12:
https://github.com/Vtheonly/nl2sql_engine/actions/runs/47457425364

The main workflow runs regression and actual neural optimization before
removing the two superseded development refs. Deletion first verifies ancestry and
uses an atomic push with expected-SHA leases, preserving all merged history and
refusing to delete branches that gained unmerged commits.

Full training, broad held-out quality, independent calibration, T4 fp16/VRAM and
live private-HF upload/restore/quota/concurrency checks remain. No CUDA device or
HF_TOKEN was available here. Wider dialect/value and constraint-group support is
listed explicitly in the task registry; canonical status is not a feature-completeness
or trained-accuracy claim.

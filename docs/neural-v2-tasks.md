# V2 task registry

`main` is the single canonical branch and V2 is the only supported semantic
implementation. V1 code and its benchmark remain recoverable through Git history.
Notebook, CLI, Python pipeline and authenticated server share the same V2 model.

| ID | Work | Current status | Evidence / remaining gate |
|---|---|---|---|
| V2-P0 | Durable cache/upload recovery, quota handling and artifact integrity | Implemented and fault-tested; reviewed old schema/record fingerprints preserved | Restart, lost commit acknowledgement, per-repository quota, cache checksum and destination tests; live private-HF validation remains |
| V2-P1 | Typed query IR, compiler, scope resolution and structural supervision | Implemented | Independent SQLite oracles; unsupported examples retained in coverage/evaluation denominators |
| V2-P2 | Shared encoder, graph, relation-aware attention, cross-attention, fusion, pointers and structural decoder | Implemented and optimized on CPU | Gradient/save-load/recovery proofs; exact block-attention output/gradient equivalence; full quality/VRAM measurement remains |
| V2-P3 | Recursive and composed query data / grammar | Implemented for the tested grammar | Six database families with independent Python result oracles, disjoint splits, cycles, nested/self joins, windows and composed recursion; learned held-out accuracy remains a training/evaluation gate |
| V2-P4 | Executable semantic negatives, neural verification, calibrated abstention | Implemented | Real CPU training; no feasible high-accuracy policy in the tiny run, so the runtime abstains |
| V2-P5 | One V2 pipeline/server/notebook/CLI, DDL/JSON registration, permissions and component resume | Implemented | Deleted V1 classifier/heads/fallbacks; public-entry-point, registration, scope/policy and source-weight tests |
| V2-P6 | Local and GitHub verification; consolidate into main | Merged into main; both superseded branches deleted | Python 3.10/3.12 regression and neural optimization passed; main-only cleanup checked ancestry and atomic ref leases. Real-data smoke repeats on source/config changes |
| V2-P7 | Full training, advanced feature breadth and deployment acceptance | Open | See explicit remaining work below |

## Fixed during canonical consolidation

- Replaced the V1 public server/training routes and removed architecture selection.
- Removed whole-query template classification, fixed semantic fusion and automatic
  join/fanout/LIMIT rewriting from supported inference.
- Replaced untyped child construction with field-type and active-binding masks.
  Schema pointers distinguish identically named columns on different tables.
- Removed the old 512-node limit. Block attention retains every visible schema node
  up to configured resource bounds and shares immutable metadata during beam search.
- Applied server table/column policies before schema/value encoding and again in SQL
  compilation. Added bounded input allocation and schema-only DDL registration.
- Honored configured microbatch sizes and correctly normalized partial accumulation
  windows and validation losses. Preserved exact interrupted-training recovery.
- Required pretrained weights at configured sources; downloaded `.bin` when no
  safetensors exist. Recorded encoder tensor provenance rather than silently using
  a random encoder from configuration alone.
- Accepted legacy SQLite quoted-string supervision only after independent database
  result checks, preserving strict identifier validation for predictions and raw
  dataset SQL. The six affected benchmark records now all ground successfully.
- Preserved reviewed compatible preprocessing keys, archived older model/optimizer
  state during migrations, and transferred compatible legacy encoder tensors only.

## Remaining work beyond simply running training

- Live private-HF authentication, upload/restore, quota exhaustion and concurrent
  writer tests need credentials and quota. Offline fault tests are not live proof.
- Full-schema T4 fp16 VRAM, throughput and interruption measurements need a GPU.
- Independent calibration/ranking, schema generalization, recursion and composition
  benchmarks require adequate trained weights and held-out evaluation, plus ablations.
- The compiler uses an explicit tested SQL production/function vocabulary. Additional
  dialect-specific functions and broader temporal/currency normalization need
  supervised data and implementation/coverage before they can be claimed supported.
- PostgreSQL/MySQL driver-specific bounded execution and permission integration
  remain open; SQLite execution and schema-only SQL compilation are available.
- Composite foreign keys are represented by their column edges; full constraint-group
  identity in the schema interchange format remains an extension.

Canonical status identifies the supported implementation. It does not certify model
accuracy or completion of every feature family from the original full-architecture
request. [Verification](canonical-v2-verification.md) records measured results.

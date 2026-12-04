# Neural V2 task registry

Continuation of `neural-nl2sql-v2-handoff.md`, based on persistence branch `02bb1aa`.
V1 has not been replaced in the serving engine. V2 is opt-in and experimental.
A compiler feature is not a learned/generalization claim.

| ID | Priority | Dependencies | Work | Implementation / test status | Evidence / blocker |
|---|---|---|---|---|---|
| V2-P0 | P0 | Existing persistence | Durable pending uploads, destination-specific sync acknowledgements, bounded cache batches, quota cooldown, optimistic commit lease, lost-response recovery | Implemented; offline fault injection passes | `test_v2_persistence.py`; real private Hub unavailable without HF_TOKEN |
| V2-P1 | P1 | V2-P0 | Versioned expression IR, alpha-renamed bindings, exact schema spelling, scope resolution, structural labels and separate caches | Implemented; execution oracles and grammar replay pass | `test_v2_ir.py`; real Spider sample coverage recorded in verification report |
| V2-P2 | P1 | V2-P1 | Shared encoder, relational graph, relation biases, bidirectional cross-attention, fusion, learned retrieval, schema/value pointers and structural decoder | Implemented; gradients, actual CPU optimization, save/load and exact interruption recovery verified | `test_v2_neural.py`, `test_v2_training.py`, `scripts/train_v2_smoke.py`; held-out composition accuracy pending |
| V2-P3 | P2 | V2-P2 | Advanced SQL and recursive representation | IR/action reconstruction and SQLite oracles implemented | Recursive CTE, nested/correlated queries, windows, set operations tested as structural/compiler features; learned held-out recursion NOT established |
| V2-P4 | P2 | V2-P2 | Verifier training with executable wrong SQL, confidence head, temperature fitting and risk policy | Implemented; real-data smoke and calibration evidence tracked separately | Controlled mutations plus actual decoder candidates; independent reliability validation and ranking quality pending |
| V2-P5 | P2 | V2-P0–P4 | Stage selector, V2 engine, authenticated API, schema-only registration, notebook, component resume and embedding persistence | Implemented; contract/API/resume tests pass | `scripts/train_v2.py`, existing `notebooks/train_nl2sql.ipynb`, `v2/runtime.py`; no production promotion |
| V2-P6 | P2 | V2-P1–P5 | Full regression, CI CPU training, real-data smoke, equal-denominator benchmark | Local verification implemented; GitHub CI and exact measured results in report | T4 VRAM/fp16 and real private Hub recovery need an authorized runtime/token |
| V2-P7 | P3 | Verified V2 quality | Adaptive large-schema retrieval, beam efficiency, ablations, broad compositional corpus, complete metric suite | Pending | Explicit 512-schema-node/4096-candidate/64-binding resource bounds currently abstain; no silent pruning |

## Remaining acceptance work

- Full BIRD/Spider training and same-database-disjoint V1/V2 quality comparison.
- Learned held-out recursion, self-joins, nested/window/set combinations and renamed schemas.
- Strong semantic verifier performance against model-generated mistakes, including fanout and NULL/duplicate errors.
- Independent calibration validation and deployment-specific selective-risk thresholds.
- Adaptive expansion beyond the explicit schema bound, sparse/hierarchical attention, hard-negative retrieval mining and ablations.
- Full neural temporal/value normalization, type inference, partial-tree scope/pointer masks and SQL feature/dialect coverage.
- Composite-constraint identity is not present in the existing SchemaBundle; the graph currently encodes its individual column edges.
- Real T4 memory/throughput and CUDA fp16 optimization; CPU autocast does not establish GPU compatibility.
- Live private-Hub tests for actual quota exhaustion, concurrent writers, fresh/existing credentials and interruption recovery.
- All nine responsibilities have trainable code paths; this is not evidence of benchmark-level accuracy for all nine.

## Preservation boundaries

Original acquisition/preprocessing modules and the V1 trainer/query-plan classifier are retained. New structural targets, graph files and schema embeddings use `preprocessing/v2/*`. V2 training lives in `<existing-run>/neural_v2` and `training/neural-v2` remotely; V1 optimizer state is never loaded into it. Compatible V1 linker encoder weights can initialize the shared backbone. Existing keys for V1 schema/processed artifacts are unchanged by the V2 parser. Checkpoint retention follows the existing configured policy; superseded verifier checkpoints are archived when the parser is extended.

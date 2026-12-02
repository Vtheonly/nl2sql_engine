# Architecture

| Layer | Module | Role |
| --- | --- | --- |
| 0 | `nl2sql.db.introspect` | SQLAlchemy introspection, FK inference, schema caching with DDL-hash invalidation |
| 1 | `nl2sql.db.value_index` | Persistent FTS5 distinct-value index for literal grounding (Unicode-aware) |
| 2 | `nl2sql.retrieval` | Hybrid BM25 + dense (column-level, max-pooled) table retrieval with 1-hop FK expansion |
| 2 | `nl2sql.models.schema_linker` | ModernBERT table/column multi-head pruning |
| 3 | `nl2sql.engine` | Skeleton-keyed template cache (RBAC/dialect/evidence-safe) |
| 4 | `nl2sql.models.structured_parser` | Supervised query-plan classifier and typed schema/value binding |
| 5 | `nl2sql.compiler.sql_compiler` | SQLGlot validation, join synthesis (alias-aware), RBAC, fan-out guard |
| 6 | `nl2sql.evaluation.evaluator` | Read-only SQLite execution (`PRAGMA query_only`, statement gate, timeouts) |
| 7 | `nl2sql.models.verifier` | ModernBERT selective correctness scorer with fitted temperature |

## Structured parser

Training abstracts labeled SQLite SELECT statements into a catalog of query plans. Table names, column names, comparison literals and multi-row limits become typed slots. A linear classifier scores catalog entries from hashed words and word pairs in the question and evidence. The default catalog holds up to 256 plans plus an abstention class. With 2,048 features, a full default head contains 526,593 trainable parameters. Retrieval, linking and verification have their own weights.

At inference the parser ranks plans, considers tables returned by the linker, binds joins to schema edges and binds predicate values to value-index matches. SQLGlot builds SQL from typed nodes. The compiler validates the result, the executor checks it, and the verifier can score it. An untrained parser returns no candidates. Encoder models handle retrieval, linking and verification.

### Coverage and evaluation

The initial catalog supports a single SELECT scope, up to four distinct tables, equality joins and column-to-literal comparisons. Projection, aggregation, grouping, ordering, and many scalar column expressions survive abstraction. Self-joins, nested SELECTs, set operations, ambiguous column references and unsupported literal expressions are excluded. An unsupported training label or unseen validation plan is assigned to the abstention class. The classifier can still misclassify a question. Inspect execution accuracy and abstention on held-out databases alongside plan coverage.

Catalogs and schema-name priors are derived from the training split. Validation questions do not add plans. The ranker, catalog fingerprint and binding metadata travel together. Old decoder weights and optimizer state are incompatible. Keep historical run directories and start a fresh structured run.

### Efficiency comparison

Use the same held-out questions, schema context, SQL execution policy, hardware, concurrency and warm-up for the structured engine and a separately measured 0.5B chatbot. Report execution accuracy on all questions, coverage and accuracy among answered questions, p50/p95 latency, peak process RAM, peak VRAM and total artifact bytes. Include all encoders in the structured-engine figures and state each system's precision. A head-to-head result is still pending.

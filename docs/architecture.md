# Canonical V2 architecture

There is one semantic implementation: `nl2sql.v2.model.NeuralParser`. The public
`NL2SQLPipeline`, CLI, notebook and `NL2SQLEngine` use it directly. Versioned `v2`
module paths are implementation names, not an alternative architecture selector.

1. The shared Transformer encodes question tokens and table/column metadata.
2. Sparse typed graph messages encode contains/belongs/PK/FK/inferred relationships.
3. Relation-aware schema attention and bidirectional question/schema attention
   process all visible nodes in blocks. No fixed top-k removes schema elements.
4. Learned gates and a retrieval scorer fuse contextual, relational, lexical and
   dense features. The scores affect decoder memory and receive supervised losses.
5. A compact recurrent decoder attends to question, schema and previous tree states.
   It predicts grammar productions and dynamic identifier/value pointers.
6. Typed field masks prevent invalid AST child types. Binding-first actions make
   table aliases visible before columns; scope masks constrain column identity,
   CTE references and correlated outer references.
7. A versioned IR and SQLGlot qualify/compile the tree, validate permitted relations
   and columns, and reject writes, unsafe functions and multi-statement input.
8. Bounded read-only execution supplies evidence. Shared semantic verifier and
   confidence heads rank executable candidates. Held-out temperature fitting and
   an explicit selective-risk policy determine whether to answer or abstain.

All nine AI responsibilities have trainable paths in this shared architecture;
they do not require nine separate encoders. Deterministic normalization and SQL
safety are not substitutes for learned natural-language interpretation.

## Memory and limits

Block attention computes each query block against every key. It avoids allocating
one full schema-by-schema attention matrix; checkpointing recomputes blocks during
backpropagation. Default explicit bounds are 16,384 schema nodes, 65,536 dynamic
candidates, 512 question tokens and 2,048 decoding actions. Exceeding a bound is
reported rather than silently truncating a schema. These bounds are configurable;
T4 VRAM and throughput must still be measured on real runs.

Schema embeddings are cached only for fixed inference weights. Training keeps
activations online. Sparse graph edges distinguish declared foreign keys from
inferred relationships; a graph cycle never creates a recursive SQL query by itself.

## Persistence and migrations

ArtifactCache and HubStore are the single persistence path. Reviewed unchanged
schema/record transforms retain their pre-consolidation keys; future transformation
edits change their fingerprints. Raw/processed data is not invalidated by parser
changes. Changed parser components can warm-start compatible tensors while old
checkpoints are archived and incompatible optimizer state is reset. Missing or
untrained semantic weights never select another SQL implementation.

Six synthetic database families supply independently checked recursive/compositional training and held-out examples, with cycles and disjoint splits. They are supervised data, not inference templates.

See the task registry for empirical acceptance gates and feature limitations.

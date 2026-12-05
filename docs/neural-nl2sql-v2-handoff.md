# Continue the canonical NL2SQL V2 engine

Repository: `Vtheonly/nl2sql_engine`. Branch: `main`. V2 is the only supported
implementation. Do not restore the V1 classifier, heuristic inference fallbacks,
or parallel architecture modes. The old source and benchmark remain in Git history.

Read README, `docs/neural-v2-tasks.md`, `docs/persistent-training.md` and
`docs/canonical-v2-verification.md` before continuing. Reuse the existing private
HF repository/work directory and preserve compatible raw/preprocessed artifacts.

Public entry points are `NL2SQLPipeline`, `NL2SQLEngine`, `nl2sql-train`,
`nl2sql-serve`, `scripts/train_colab.py` and the existing notebook. They all use the
shared-encoder compositional code under `src/nl2sql/v2`; there is no architecture
selector. Three training stages are parser, verifier and calibration.

The canonical consolidation adds typed field/scope masks, full-memory block
attention, correctly weighted microbatches, source-weight/provenance checks,
permission filtering before encoding, JSON/DDL registration, component migrations
and six independently checked synthetic database families. Existing compatible
benchmark schema/value/processed caches were reused in real smoke testing.

Continue from the open acceptance work in the task registry: full training and
held-out quality, actual T4 memory/precision/recovery, live private-HF faults,
independent verifier/calibration metrics and broader dialect/value/constraint
coverage. Small CPU runs and structural/oracle tests do not establish useful
NL2SQL accuracy or learned recursive generalization.

The main CI validates Python 3.10/3.12 and neural optimization/SQL execution. Its
cleanup job removes only the two superseded development refs after verifying their
commits are ancestors of main, with atomic force-with-lease deletion. Do not delete
unmerged work or weaken database permissions/RLS.

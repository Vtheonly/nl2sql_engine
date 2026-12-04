# Hugging Face persistence refactor — development handoff

This is a work-in-progress snapshot pushed at the user's request to preserve all
changes before further validation. Do not treat it as a verified release.

## Current implementation

- The notebook installs the source tree explicitly and adds `src` to the active
  kernel's import path. It checks out `work/hf-persistent-training`, so opening the
  development notebook does not accidentally execute the older main branch.
- Central settings cover CPU debug/full GPU modes, private Hugging Face storage,
  datasets, models, training, caching, checkpoints, evaluation and monitoring.
- `HF_TOKEN` comes from Colab Secrets or the process environment. It is excluded
  from serialized configurations. No credential has been added to the repository.
- Dataset work uses local disk. There is no Drive mount or storage integration in
  the updated notebook or new modules.
- The Hub store authenticates, inspects or creates a private dataset repository,
  checks write/read access, commits artifact manifests atomically, verifies file
  checksums, retries transient failures and downloads pinned artifact revisions.
- Component caches cover database schemas/value indexes, processed record shards,
  static tokenized inputs, structured parser features and verifier sample chunks.
- Training uploads checkpoint state and best model artifacts at configured
  checkpoint intervals and epoch completion. Checkpoints include optimizer,
  scheduler, scaler and RNG state. Stage completion records permit skipping
  compatible completed models. Evaluation persists predictions and reports.
- Extraction has byte progress, disk-space checks and a per-file journal. Training
  has batch progress and step metrics. A periodic resource monitor reports CPU,
  RAM, disk and GPU information where available.

## Verification actually performed

- All Python source files compiled successfully using `compileall`.
- All notebook code cells parsed successfully with Python's AST parser.
- Importing `nl2sql.colab.create_pipeline` succeeded in the installed environment.
- An offline regression run was started during implementation and reached more
  than 74% without a reported failure at that point. It did not provide a final
  captured result, and later edits were made. It is **not** a passing suite result.
- No private Hugging Face authentication, upload/download round-trip, full Colab
  training, or interrupted remote recovery test has been completed here.

## Required follow-up before a long run or merging

1. Update notebook contract tests for the new settings/setup API and remove their
   assumptions about the former notebook's storage setup. Dataset load test doubles
   also need to accept the newly passed source `revision` argument.
2. Run the full offline test suite and fix failures. Add fault-injection tests for
   corrupt manifests, interrupted shard writes, transient uploads, scoped token
   failures, checksum failures, and mid-epoch checkpoint restore.
3. Exercise the new static-input batching with each real model's tokenizer. Keep
   stochastic schema perturbation online; its RNG recovery still needs review.
4. Verify all cache scopes and local-completion markers. Audit invalidation for
   changes to model weights, schema content and configuration. Narrow any overly
   broad invalidation and avoid repeated parser-catalog work on a valid cache hit.
5. Test fresh and existing private Hub repositories with a newly issued token in
   Secrets. The token shown in the user's screenshot was exposed and should be
   revoked. Do not copy that token into this code or the notebook.
6. Check CPU debug sampling retains enough independent databases for validation,
   and confirm modern encoder compatibility and GPU memory use on a Colab T4.
7. Finish the CLI/config/documentation migration. `scripts/train_colab.py` still
   uses its earlier Hub-disabled behavior; defaults outside this notebook were
   not yet migrated. The older Hub artifact facade still exists for compatibility.
8. Review synchronization volume and checkpoint retention. Removing old files from
   the latest Hub revision does not reclaim historical Git/LFS storage. Raw
   dataset persistence is opt-in (`persist_raw`) and requires redistribution
   permission and substantial storage; without it raw databases must be acquired
   from their source after loss of the local runtime.
9. Persist remaining reusable computations, such as schema embeddings, where they
   depend only on a fixed trained encoder. Dynamic activations and augmentation
   should remain online. Evaluation currently caches predictions; resumed metric
   computation can still repeat reference/prediction SQL execution.

Recovery can only restore the most recently **successfully uploaded** checkpoint
or shard. Unexpected termination can lose subsequent work; no final-save callback
can guarantee recovery of state that was never uploaded.

## Resume this engineering work

Start from branch `work/hf-persistent-training`. Review this handoff, run
`python -m pytest -ra`, then implement and verify the remaining points above.
The architecture remains a compact encoder-based linker, discriminative structured
parser, verifier, and late fusion; no generative NL-to-SQL model was introduced.

## Follow-up validation changes

- Migrated the CLI to the same persistent setup as the notebook, with explicit local-only mode.
- Updated notebook contract tests for the new API and added AST parsing.
- Added offline fault-injection tests for interrupted builds, failed uploads, malformed manifests and checksums.
- Cache builds now use clean staging directories and publish before marking completion.
- Live private Hub round-trip and full GPU training remain acceptance gates; do not treat an offline suite as proof of either.

Further fixes: safe tensor-cache serialization (no arbitrary tokenizer-object unpickling),
round-robin CPU-debug database selection, deterministic per-example schema perturbation,
cache identity incorporating schema/model contents, and checkpoint selection that preserves
newer compatible local state rather than replacing it with an older remote snapshot.
The Colab SSH workflow requires both COLAB_ADC_JSON and HF_TOKEN Actions secrets;
no training checkpoint archives are uploaded to the public GitHub repository.


## Next Codex session (2026-12-04)
Read [NL2SQL V2 neural architecture and implementation handoff](neural-nl2sql-v2-handoff.md). The latest Colab job hit HF commit rate limits; commit 2aadfcd batches cache uploads and retains completed local data. Do not restart the runtime filesystem. Verify CI and real resume before switching to V2. The handoff includes the full design and audit of rigid semantic components.

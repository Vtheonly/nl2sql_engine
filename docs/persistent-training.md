# Canonical V2 persistence and resume

Use `main` and the existing notebook/`scripts/train_colab.py`. There is one V2
pipeline. Keep the current work directory, run name and private HF repository.
The former development branches and V1 implementation are retained in Git history.

- HF_TOKEN comes from Colab Secrets/environment and is excluded from serialized config.
- Raw data, schema bundles, value indexes and processed records keep their compatible
  pre-consolidation cache paths. Reviewed transformation signatures allow reuse;
  subsequent changes to those transforms invalidate the affected keys.
- Versioned V2 labels and graph metadata use `preprocessing/v2/structural`. Fixed
  inference embeddings use `preprocessing/v2/embeddings`. Synthetic compositional
  data uses its own reproducible namespace and disjoint database families.
- Local completion, pending upload journals and verified destination acknowledgements
  are separate states. Upload batches obey cache file/byte bounds and repo cooldowns.
  Server-accepted commits with lost responses are rediscovered and verified.
- Component state remains in `<run>/neural_v2` and `training/neural-v2` remotely.
  Checkpoints include model, optimizer, scheduler, scaler, RNG, epoch and batch position.
  Unchanged runs resume compatible checkpoints. Changed component/data identities can
  warm-start validated tensors while older models/checkpoints are archived.
- Encoder provenance is fingerprinted. Configured pretrained sources must provide
  actual weights. Compatible old linker encoder tensors can initialize V2; no old
  semantic heads/classifier or incompatible optimizer is used.
- A remote snapshot does not replace newer compatible local progress. Recovery can
  only restore the latest successfully uploaded state; later unuploaded work may be
  lost if the runtime filesystem disappears.
- No Google Drive storage or public training-weight upload is used. Raw dataset
  upload is opt-in and subject to licensing/privacy authority.

After code updates, start a fresh Python process/kernel using the same runtime
filesystem. Do not factory-reset storage to recover from a quota error. Known
long quota cooldowns fail promptly while retaining local completed artifacts.

Real private-HF recovery and full T4 training remain acceptance checks; no token or
CUDA device was available in the engineering environment. See the
[task registry](neural-v2-tasks.md) and [current evidence](canonical-v2-verification.md).

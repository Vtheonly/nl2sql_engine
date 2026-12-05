from __future__ import annotations

from pathlib import Path
from typing import Literal, Optional

import yaml
from pydantic import BaseModel, Field, model_validator


class DataConfig(BaseModel):
    data_dir: Path = Path("./workspace/data")
    use_bird: bool = True
    use_bird_filtered_train: bool = True
    use_spider: bool = False
    use_compositional_data: bool = True
    spider_db_zip: Optional[Path] = None
    spider_db_url: Optional[str] = None
    val_ratio_by_db: float = Field(default=0.15, ge=0.05, le=0.5)
    schema_perturbation_prob: float = Field(default=0.35, ge=0.0, le=1.0)
    max_distinct_values_per_col: int = Field(default=10000, ge=100)
    # Non-text columns (ints, dates, enums) are only indexed when they carry at
    # most this many distinct values; genuinely high-cardinality numerics (ids,
    # amounts) stay out of the literal-grounding index.
    low_cardinality_max_distinct: int = Field(default=100, ge=2, le=1000)
    timeout_sec: int = Field(default=120, ge=10)
    dataset_revision: str = "main"
    dataset_revisions: dict[str, str] = Field(default_factory=dict)
    spider_db_repo_id: str = "prem-research/spider"
    spider_db_revision: str = "2abe051bece3132d964271f79dc8589a84e63d06"
    max_samples_per_split: Optional[int] = Field(default=None, ge=1)
    preprocessing_shard_size: int = Field(default=128, ge=1)


class ModelConfig(BaseModel):
    encoder_model_id: str = "answerdotai/ModernBERT-base"
    hidden_size: int = Field(default=128, ge=16)
    attention_heads: int = Field(default=4, ge=1)
    dropout: float = Field(default=0.1, ge=0, lt=1)
    attention_chunk_size: int = Field(default=64, ge=1)
    max_schema_nodes: int = Field(default=16384, ge=1)
    max_candidates: int = Field(default=65536, ge=1)
    max_question_tokens: int = Field(default=512, ge=8)
    max_actions: int = Field(default=2048, ge=16)
    num_return_candidates: int = Field(default=4, ge=1)
    decode_timeout_sec: float = Field(default=10, gt=0)
    calibration_target_accuracy: float = Field(default=0.95, gt=0, le=1)
    calibration_min_answers: int = Field(default=20, ge=1)

    @model_validator(mode="before")
    @classmethod
    def migrate_shared_encoder(cls, value):
        if not isinstance(value,dict):return value
        value=dict(value)
        legacy=value.pop("linker_model_id",None)
        if legacy:
            if "encoder_model_id" in value and value["encoder_model_id"]!=legacy:
                raise ValueError("Conflicting encoder_model_id and legacy linker_model_id")
            value["encoder_model_id"]=legacy
        retired={"embedder_model_id","verifier_model_id","parser_max_plans","linker_max_length",
                 "verifier_max_length","linker_recall_pos_weight","linker_threshold",
                 "linker_min_tables","linker_max_tables","abstention_threshold","abstention_margin"}
        for key in retired:value.pop(key,None)
        return value

    @model_validator(mode="after")
    def validate_heads(self):
        if self.hidden_size % self.attention_heads:
            raise ValueError("hidden_size must be divisible by attention_heads")
        return self


class TrainingConfig(BaseModel):
    stage: Literal["parser", "verifier", "calibration", "all", "prepare"] = "all"
    output_dir: Path = Path("./workspace/runs/exp01")
    epochs: int = Field(default=5, ge=1)
    batch_size: int = Field(default=1, ge=1)
    grad_accum_steps: int = Field(default=4, ge=1)
    learning_rate: float = Field(default=5e-5, gt=0.0)
    weight_decay: float = Field(default=0.01, ge=0.0)
    warmup_ratio: float = Field(default=0.06, ge=0.0, le=0.5)
    max_grad_norm: float = Field(default=1.0, gt=0.0)
    mixed_precision: Literal["no", "fp16", "bf16"] = "fp16"
    device: Optional[str] = None
    eval_every_epochs: int = Field(default=1, ge=1)
    save_every_steps: int = Field(default=250, ge=10)
    keep_last_k_checkpoints: int = Field(default=3, ge=1)
    early_stopping_patience: int = Field(default=3, ge=1)
    resume_from: Optional[str] = "auto"
    # Tokenization is precomputed; forking workers after encoder initialization
    # can deadlock OpenMP/CUDA. Explicitly opt into workers when appropriate.
    num_workers: int = 0
    # Warmup-Stable-Decay (WSD) replaces the fixed-horizon cosine by default:
    # extending training across multiple Colab sessions never decays the LR to
    # exactly zero, so resumed runs keep learning instead of freezing.
    lr_schedule: Literal["wsd", "cosine"] = "wsd"
    # LR floor during the final decay phase, as a fraction of the peak LR.
    wsd_final_lr_ratio: float = Field(default=0.1, ge=0.0, le=1.0)
    # Fraction of the *planned* optimizer steps reserved for the final decay phase.
    wsd_decay_ratio: float = Field(default=0.3, ge=0.05, le=1.0)
    # Chunk size for verifier negative mining (table selection + compilation run
    # per chunk instead of one monolithic record loop).
    mining_batch_size: int = Field(default=32, ge=1)
    # Cut activation memory for long-context encoders (ModernBERT at 4096 tokens on
    # free-tier GPUs) at the cost of a recompute pass.
    gradient_checkpointing: bool = False
    log_every_steps: int = Field(default=10, ge=1)
    precompute_inputs: bool = True


class HubConfig(BaseModel):
    enabled: bool = False
    repo_id: Optional[str] = None
    # Runtime input only. Snapshots and checkpoint config dumps share this model.
    token: Optional[str] = Field(default=None, exclude=True, repr=False)
    private: bool = True
    push_checkpoints: bool = False
    push_final_models: bool = True
    push_eval_reports: bool = True
    repo_type: Literal["model", "dataset"] = "dataset"
    retries: int = Field(default=4, ge=1, le=10)
    sync_every_checkpoints: int = Field(default=1, ge=1)
    persist_raw: bool = False
    cache_enabled: bool = True
    run_name: str = "structured_v2"
    min_commit_interval_sec: float = Field(default=30, ge=0, le=60)
    sync_state_dir: Optional[Path] = None


class EngineConfig(BaseModel):
    project_name: str = "nl2sql-engine"
    work_dir: Path = Path("./workspace")
    seed: int = 42
    data: DataConfig = Field(default_factory=DataConfig)
    models: ModelConfig = Field(default_factory=ModelConfig)
    training: TrainingConfig = Field(default_factory=TrainingConfig)
    hub: HubConfig = Field(default_factory=HubConfig)


def load_config(path: str | Path, overrides: Optional[dict] = None) -> EngineConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    if overrides:
        for k, v in overrides.items():
            if isinstance(v, dict) and isinstance(raw.get(k), dict):
                raw[k].update(v)
            else:
                raw[k] = v
    return EngineConfig.model_validate(raw)


def save_config(cfg: EngineConfig, path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.safe_dump(cfg.model_dump(mode="json"), sort_keys=False), encoding="utf-8")
    return out


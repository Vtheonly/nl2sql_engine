"""Notebook setup and centralized settings. Credentials stay in process memory."""
from __future__ import annotations

import os
from pathlib import Path

import torch
from huggingface_hub import HfApi, snapshot_download

from nl2sql.config import load_config
from nl2sql.artifacts.store import HubStore
from nl2sql.pipeline import NL2SQLPipeline
from nl2sql.utils.logging import get_logger

logger = get_logger(__name__)


def secret_token():
    token = os.environ.get("HF_TOKEN")
    if not token:
        try:
            from google.colab import userdata
            token = userdata.get("HF_TOKEN")
        except Exception:
            raise RuntimeError("Add HF_TOKEN in Colab Secrets and enable notebook access, then rerun Section 2.") from None
    if not token:
        raise RuntimeError("HF_TOKEN is empty")
    os.environ["HF_TOKEN"] = token
    return token


def create_pipeline(settings, config_file="configs/default_train.yaml"):
    if settings.get("architecture", "v2") != "v2":
        raise ValueError("V2 is the only supported architecture")
    root = Path(settings.get("work_dir", "/content/nl2sql-work"))
    mode = settings.get("mode", "full")
    if mode not in ("full", "cpu_debug"):
        raise ValueError("mode must be 'full' or 'cpu_debug'")
    device = settings.get("device", "auto")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() and mode == "full" else "cpu"
    precision = ("bf16" if device == "cuda" and torch.cuda.is_bf16_supported() else "no")
    if device == "cuda" and precision == "no":
        precision = "fp16"
    run_name = settings.get("run_name", "structured_v2")
    if not run_name or run_name in (".", "..") or Path(run_name).name != run_name or "\\" in run_name:
        raise ValueError("run_name must be a directory name")
    overrides = {
        "work_dir": str(root), "seed": settings.get("seed", 42),
        "data": {"data_dir": str(root / "data"), "use_bird": mode == "full", "use_spider": mode == "cpu_debug",
                 "max_samples_per_split": 32 if mode == "cpu_debug" else None,
                 "preprocessing_shard_size": settings.get("shard_size", 128)},
        "models": {},
        "training": {"stage": settings.get("components", "all"), "device": device, "mixed_precision": precision,
                     "epochs": settings.get("epochs", 1 if mode == "cpu_debug" else 3),
                     "batch_size": settings.get("batch_size", 1), "grad_accum_steps": settings.get("grad_accum_steps", 4),
                     "learning_rate": settings.get("learning_rate", 5e-5), "num_workers": 0,
                     "gradient_checkpointing": device == "cuda",
                     "save_every_steps": settings.get("save_every_steps", 50),
                     "log_every_steps": settings.get("log_every_steps", 10),
                     "resume_from": "auto" if settings.get("resume", True) else None,
                     "output_dir": str(root / "runs" / run_name)},
        "hub": {"enabled": settings.get("hub_enabled", True), "repo_id": settings.get("repo_id"),
                "repo_type": "dataset", "private": settings.get("private", True), "run_name": run_name,
                "push_checkpoints": True, "persist_raw": settings.get("persist_raw", False),
                "sync_every_checkpoints": settings.get("sync_every_checkpoints", 1),
                "cache_enabled": settings.get("cache_enabled", True)},
    }
    for group in ("data", "models", "training", "hub"):
        overrides[group].update(settings.get(group, {}))
    cfg = load_config(config_file, overrides)
    cfg.hub.sync_state_dir = root / "hub-sync"
    if cfg.hub.enabled:
        cfg.hub.token = secret_token()
        store = HubStore(cfg.hub).initialize()
    else:
        store = None
    # Pin each data source separately: unrelated source updates do not invalidate
    # schema caches whose database contents are unchanged.
    if settings.get("resolve_sources", settings.get("operation") != "infer"):
        api = HfApi(token=cfg.hub.token or os.environ.get("HF_TOKEN"))
        repos = []
        if cfg.data.use_bird:
            repos.extend(["birdsql/bird23-train-filtered", "birdsql/bird_sql_dev_20251106", "birdsql/bird_mini_dev"])
        if cfg.data.use_spider:
            repos.append("xlangai/spider")
        for repo in repos:
            revision = cfg.data.dataset_revisions.get(repo, cfg.data.dataset_revision)
            cfg.data.dataset_revisions[repo] = api.dataset_info(repo, revision=revision).sha
            logger.info("Pinned dataset %s @ %s", repo, cfg.data.dataset_revisions[repo])
        fields = () if settings.get("operation") in ("prepare","evaluate","infer") else ("encoder_model_id",)
        for field in fields:
            model_id = getattr(cfg.models, field)
            if Path(model_id).is_dir():
                continue
            info = api.model_info(model_id)
            revision = info.sha
            safe = any(getattr(f,"rfilename","").endswith(".safetensors") for f in getattr(info,"siblings",[]) or [])
            weights = "*.safetensors" if safe else "pytorch_model*.bin"
            logger.info("Cache/download encoder %s @ %s", model_id, revision)
            local = snapshot_download(model_id, revision=revision,
                    allow_patterns=["*.json", "*.txt", "*.model", weights],
                    ignore_patterns=["onnx/*", "openvino/*", "coreml/*"], token=cfg.hub.token)
            setattr(cfg.models, field, local)
    logger.info("Run %s | mode=%s device=%s precision=%s local=%s", run_name, mode, device, precision, root)
    return NL2SQLPipeline(cfg, store=store)

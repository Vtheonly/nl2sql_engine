"""Canonical resumable optimizer loop. Neural semantics live in the V2 model."""
from __future__ import annotations
import itertools
import math
import json
import time
from pathlib import Path
from typing import Any, Optional
import torch
from torch import nn
from torch.utils.data import DataLoader
from transformers import get_cosine_schedule_with_warmup
from tqdm.auto import tqdm
from nl2sql.config import EngineConfig
from nl2sql.datasets.tokenized import precompute_inputs
from nl2sql.training.checkpoint import CheckpointManager
from nl2sql.utils.logging import get_logger, get_resource_stats
from nl2sql.utils.repro import set_seed
logger=get_logger(__name__)

def _build_wsd_scheduler(
    optimizer: torch.optim.Optimizer,
    total_steps: int,
    warmup_steps: int,
    decay_steps: int,
    final_lr_ratio: float,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Warmup-Stable-Decay LR schedule (extension-proof).

    Fixed-horizon cosine schedules hit ``lr = 0.0`` exactly at the planned horizon:
    whenever training is later extended (more epochs, a fresh Colab account taking
    over mid-run), the resumed optimizer sits at zero LR and learns nothing.
    WSD instead decays only over the final ``decay_steps`` window and plateaus at
    ``final_lr_ratio * peak`` afterwards, so any extension keeps a live LR.
    """

    def wsd_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return step / max(1, warmup_steps)
        if step >= total_steps:
            return final_lr_ratio
        decay_start = max(warmup_steps, total_steps - decay_steps)
        if step < decay_start:
            return 1.0
        span = max(1, total_steps - decay_start)
        progress = (step - decay_start) / span
        return final_lr_ratio + (1.0 - final_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, wsd_lambda)


class TrainingLoop:
    """Resumable optimizer loop shared by the V2 parser and semantic verifier."""

    def __init__(self, cfg: EngineConfig) -> None:
        self.cfg = cfg
        self.artifact_cache = None
        set_seed(cfg.seed)
        self.device = torch.device(cfg.training.device or ("cuda" if torch.cuda.is_available() else "cpu"))
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested for training but is unavailable in this runtime.")
        self.ckpt_mgr = CheckpointManager(cfg.training.output_dir, keep_last_k=cfg.training.keep_last_k_checkpoints)
        self.metrics_history: list[dict[str, Any]] = []

    def _amp_dtype(self) -> Optional[torch.dtype]:
        if self.device.type != "cuda" or self.cfg.training.mixed_precision == "no":
            return None
        if self.cfg.training.mixed_precision == "bf16":
            if torch.cuda.is_bf16_supported():
                return torch.bfloat16
            logger.info("BF16 unavailable; using fp16 on this CUDA device")
            return torch.float16
        return torch.float16

    def _loader(self, dataset: Any, collate: Any, batch_size: int, shuffle: bool) -> DataLoader:
        # A seeded generator makes each epoch's shuffle reproducible from the run
        # seed alone: the trainer reseeds it per epoch (seed + epoch) before
        # iterating, which is what lets a mid-epoch resume replay the EXACT same
        # batch order and fast-forward to the interruption point.
        if self.artifact_cache is not None and self.cfg.training.precompute_inputs and collate is not None:
            dataset, collate = precompute_inputs(dataset, collate, self.artifact_cache, self.cfg)
        gen = torch.Generator() if shuffle else None
        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            collate_fn=collate,
            num_workers=self.cfg.training.num_workers,
            generator=gen,
        )

    def _make_scheduler(self, optimizer: torch.optim.Optimizer, total_steps: int, tcfg: Any) -> Any:
        if tcfg.lr_schedule == "cosine":
            return get_cosine_schedule_with_warmup(
                optimizer, num_warmup_steps=int(total_steps * tcfg.warmup_ratio), num_training_steps=total_steps
            )
        return _build_wsd_scheduler(
            optimizer,
            total_steps=total_steps,
            warmup_steps=int(total_steps * tcfg.warmup_ratio),
            decay_steps=max(1, int(total_steps * tcfg.wsd_decay_ratio)),
            final_lr_ratio=float(tcfg.wsd_final_lr_ratio),
        )

    def _run_generic_loop(
        self,
        stage: str,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader],
        forward_step_fn,
        save_fn,
    ) -> dict[str, Any]:
        if len(train_loader) == 0:
            raise ValueError(f"No training inputs for {stage}; inspect rejected SQL and verifier sample counts")
        model = model.to(self.device)
        tcfg = self.cfg.training
        optimizer = torch.optim.AdamW(model.parameters(), lr=tcfg.learning_rate, weight_decay=tcfg.weight_decay)
        # Exact step count: floor division undercounted whenever the last partial
        # accumulation window remained, decaying the LR schedule to zero early.
        total_steps = max(1, math.ceil(len(train_loader) / tcfg.grad_accum_steps) * tcfg.epochs)
        scheduler = self._make_scheduler(optimizer, total_steps, tcfg)
        amp_dtype = self._amp_dtype()
        scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))

        start_epoch = 0
        resume_skip_batches = 0
        global_step = 0
        best_val_loss = float("inf")
        patience_left = tcfg.early_stopping_patience
        history: list[dict[str, Any]] = []

        resume_dir = self.ckpt_mgr.resolve_resume_path(stage, tcfg.resume_from)
        if resume_dir is not None:
            payload = self.ckpt_mgr.load(
                resume_dir, model=model, optimizer=optimizer, scheduler=scheduler, scaler=scaler, map_location=str(self.device)
            )
            # End-of-epoch checkpoints record the NEXT epoch to run with
            # batch_idx_in_epoch == 0; mid-epoch saves record the CURRENT epoch plus
            # the number of its batches already processed, so resume fast-forwards
            # through the deterministic per-epoch shuffle (itertools.islice) and
            # processes exactly the untrained remainder -- multi-day epochs never
            # silently skip their tail batches again.
            start_epoch = int(payload["epoch"])
            resume_skip_batches = int(payload.get("batch_idx_in_epoch", 0) or 0)
            global_step = int(payload["global_step"])
            best_val_loss = float(payload["best_metric"])
            patience_left = int(payload.get("patience_left", tcfg.early_stopping_patience))
            history = list(payload.get("metrics_history", []))
            if resume_skip_batches:
                logger.info(
                    "Resumed stage='%s' from %s MID-EPOCH %d at batch %d/%d",
                    stage, resume_dir, start_epoch + 1, resume_skip_batches, len(train_loader),
                )
            else:
                logger.info("Resumed stage='%s' from %s (epoch=%d, step=%d)", stage, resume_dir, start_epoch, global_step)

        n_loader_batches = len(train_loader)
        for epoch in range(start_epoch, tcfg.epochs):
            # Deterministic per-epoch shuffle: reseed the loader's generator before
            # iteration so batch order depends only on (seed, epoch) -- identical on
            # a resumed run, which is what mid-epoch fast-forwarding requires.
            loader_gen = getattr(train_loader, "generator", None)
            if loader_gen is not None:
                loader_gen.manual_seed(self.cfg.seed + epoch)
            if hasattr(train_loader.dataset, "set_epoch"):
                train_loader.dataset.set_epoch(epoch)
            skip = resume_skip_batches if epoch == start_epoch else 0
            epoch_iter = itertools.islice(iter(train_loader), skip, None)

            model.train()
            optimizer.zero_grad(set_to_none=True)
            running_loss = 0.0
            n_batches = 0
            n_examples = 0

            epoch_start = time.perf_counter()
            progress = tqdm(epoch_iter, total=n_loader_batches - skip,
                            desc=f"{stage} epoch {epoch + 1}/{tcfg.epochs}", unit="batch")
            for step_idx, batch in enumerate(progress):
                # Absolute batch index within the epoch: grad-accum windows and the
                # epoch-end boundary must line up with the original (pre-interruption)
                # indexing, not with the resumed remainder's local index.
                abs_idx = skip + step_idx
                with torch.amp.autocast(device_type=self.device.type, dtype=amp_dtype, enabled=(amp_dtype is not None)):
                    loss = forward_step_fn(model, batch, self.device)
                    window_start = (abs_idx // tcfg.grad_accum_steps) * tcfg.grad_accum_steps
                    window_size = min(tcfg.grad_accum_steps, n_loader_batches - window_start)
                    size=getattr(train_loader,'batch_size',None)
                    if size and hasattr(train_loader.dataset,'__len__'):
                        count=len(train_loader.dataset)
                        loaded=count if not train_loader.drop_last else n_loader_batches*size
                        batch_examples=min(size,loaded-abs_idx*size)
                        window_examples=min(window_size*size,loaded-window_start*size)
                        loss_scaled=loss*batch_examples/window_examples
                    else:
                        batch_examples=1
                        loss_scaled=loss/window_size

                scaler.scale(loss_scaled).backward()
                running_loss += float(loss.item()) * batch_examples
                n_examples += batch_examples
                n_batches += 1

                if (abs_idx + 1) % tcfg.grad_accum_steps == 0 or (abs_idx + 1) == n_loader_batches:
                    scaler.unscale_(optimizer)
                    grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg.max_grad_norm))
                    scaler.step(optimizer)
                    scaler.update()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                    global_step += 1
                    progress.set_postfix(loss=round(float(loss.item()), 4), lr=scheduler.get_last_lr()[0], step=global_step)
                    if global_step % tcfg.log_every_steps == 0:
                        metric = {"stage": stage, "epoch": epoch + 1, "batch": abs_idx + 1,
                                  "batches": n_loader_batches, "step": global_step, "steps": total_steps,
                                  "loss": float(loss.item()), "lr": scheduler.get_last_lr()[0],
                                  "gradient_norm": grad_norm,
                                  "batches_per_sec": n_batches / max(time.perf_counter() - epoch_start, 1e-6),
                                  "resources": get_resource_stats()}
                        logger.info("Training: %s", metric)
                        metric_file = Path(tcfg.output_dir) / "metrics" / f"{stage}.jsonl"
                        metric_file.parent.mkdir(parents=True, exist_ok=True)
                        with metric_file.open("a") as f:
                            f.write(json.dumps(metric) + "\n")

                    if global_step % tcfg.save_every_steps == 0 and (abs_idx + 1) < n_loader_batches:
                        # Mid-epoch save: current epoch + batches already processed,
                        # so an interrupted multi-day epoch resumes at this exact
                        # batch instead of discarding its untrained tail.
                        self.ckpt_mgr.save(
                            stage=stage, model=model, optimizer=optimizer, scheduler=scheduler,
                            scaler=scaler, epoch=epoch, global_step=global_step,
                            best_metric=best_val_loss, config_dict=self.cfg.model_dump(mode="json"),
                            metrics_history=history, is_best=False, patience_left=patience_left,
                            batch_idx_in_epoch=abs_idx + 1,
                        )

            train_loss = running_loss / max(n_examples, 1)
            val_loss = train_loss
            if val_loader is not None and (epoch + 1) % tcfg.eval_every_epochs == 0:
                model.eval()
                v_sum, v_cnt = 0.0, 0
                with torch.no_grad():
                    for val_idx,batch in enumerate(tqdm(val_loader, desc=f"{stage} validation", unit="batch")):
                        with torch.amp.autocast(device_type=self.device.type, dtype=amp_dtype, enabled=(amp_dtype is not None)):
                            size=getattr(val_loader,'batch_size',None)
                            weight=min(size,len(val_loader.dataset)-val_idx*size) if size else 1
                            v_sum += float(forward_step_fn(model,batch,self.device).item()) * weight
                        v_cnt += weight
                val_loss = v_sum / max(v_cnt, 1)

            is_best = val_loss < best_val_loss
            if is_best:
                best_val_loss = val_loss
                patience_left = tcfg.early_stopping_patience
                save_fn(model, Path(tcfg.output_dir) / "artifacts" / stage)
            else:
                patience_left -= 1

            record = {
                "stage": stage,
                "epoch": epoch + 1,
                "global_step": global_step,
                "train_loss": round(train_loss, 5),
                "val_loss": round(val_loss, 5),
                "lr": float(scheduler.get_last_lr()[0]),
                "is_best": is_best,
                "resources": get_resource_stats(),
            }
            history.append(record)
            logger.info("[%s] Epoch %d/%d | train=%.4f | val=%.4f | lr=%.2e", stage, epoch + 1, tcfg.epochs, train_loss, val_loss, record["lr"])

            self.ckpt_mgr.save(
                stage=stage, model=model, optimizer=optimizer, scheduler=scheduler,
                scaler=scaler, epoch=epoch + 1, global_step=global_step,
                best_metric=best_val_loss, config_dict=self.cfg.model_dump(mode="json"),
                metrics_history=history, is_best=is_best, patience_left=patience_left,
                batch_idx_in_epoch=0,
            )
            if patience_left <= 0:
                logger.info("[%s] Early stopping triggered at epoch %d", stage, epoch + 1)
                break

        self.metrics_history.extend(history)
        return {"stage": stage, "best_val_loss": best_val_loss, "history": history, "artifact_dir": str(Path(tcfg.output_dir) / "artifacts" / stage)}


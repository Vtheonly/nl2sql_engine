"""Train and evaluate the structured NL2SQL pipeline with persistent Hub storage."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from nl2sql.colab import create_pipeline
from nl2sql.utils.logging import ResourceMonitor


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--mode", choices=["full", "cpu_debug"], default="full")
    parser.add_argument("--repo-id", default=None)
    parser.add_argument("--work-dir", default="./workspace")
    parser.add_argument("--run-name", default="structured_v2")
    parser.add_argument("--local-only", action="store_true", help="Explicitly disable persistent Hub storage")
    parser.add_argument("--persist-raw", action="store_true", help="Requires dataset redistribution permission")
    parser.add_argument("--eval-max-samples", type=int, default=None)
    args = parser.parse_args()
    if args.epochs < 1 or (args.eval_max_samples is not None and args.eval_max_samples < 1):
        parser.error("epochs and evaluation limit must be positive")
    if args.mode == "full" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; use --mode cpu_debug for CPU testing")
    settings = {
        "mode": args.mode, "epochs": args.epochs, "repo_id": args.repo_id,
        "work_dir": args.work_dir, "run_name": args.run_name,
        "hub_enabled": not args.local_only, "persist_raw": args.persist_raw,
    }
    with ResourceMonitor(30):
        pipeline = create_pipeline(settings)
    log = Path(pipeline.cfg.training.output_dir) / "logs" / "resources.jsonl"
    with ResourceMonitor(30, log):
        print(json.dumps(pipeline.prepare_data(), indent=2), flush=True)
        print(json.dumps(pipeline.train(), indent=2), flush=True)
        for split in ("val", "minidev", "test"):
            metrics = pipeline.evaluate(split=split, max_samples=args.eval_max_samples)
            print(metrics.model_dump_json(indent=2), flush=True)
    print("Synchronized storage:", pipeline.push_artifacts(), flush=True)


if __name__ == "__main__":
    main()

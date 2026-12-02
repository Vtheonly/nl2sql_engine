"""Train the non-generative structured NL2SQL pipeline on a Colab GPU."""
from __future__ import annotations

import argparse
import json

import torch

from nl2sql.pipeline import NL2SQLPipeline


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=5)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; refusing to train on CPU")
    bf16 = torch.cuda.is_bf16_supported()
    print(f"GPU: {torch.cuda.get_device_name(0)}; bf16={bf16}", flush=True)
    pipeline = NL2SQLPipeline.from_config_file(
        "configs/default_train.yaml",
        overrides={
            "training": {
                "stage": "all",
                "device": "cuda",
                "epochs": args.epochs,
                "output_dir": "./workspace/runs/colab-structured",
                "batch_size": 2,
                "grad_accum_steps": 16,
                "gradient_checkpointing": True,
                "mixed_precision": "bf16" if bf16 else "no",
            },
            "hub": {"enabled": False},
        },
    )
    print(json.dumps(pipeline.prepare_data(), indent=2), flush=True)
    print(pipeline.train(), flush=True)
    for split in ("val", "minidev", "test"):
        metrics = pipeline.evaluate(split=split)
        print(metrics.model_dump_json(indent=2), flush=True)


if __name__ == "__main__":
    main()

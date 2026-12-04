"""Persistent deterministic model inputs. Stochastic schema augmentation stays online."""
from __future__ import annotations

from pathlib import Path
import torch
from torch.utils.data import Dataset
from tqdm.auto import tqdm

from nl2sql.artifacts.store import fingerprint, code_versions, dependency_versions
from nl2sql.artifacts.cache import record_key


class InputDataset(Dataset):
    def __init__(self, items):
        self.items = items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        return self.items[index]


class MergeInputs:
    def __init__(self, pad_id=0):
        self.pad_id = pad_id

    def __call__(self, batch):
        def merge(values, key=""):
            first = values[0]
            if isinstance(first, dict):
                return {k: merge([v[k] for v in values], k) for k in first}
            if isinstance(first, list):
                return [item for v in values for item in v]
            if isinstance(first, torch.Tensor):
                if first.ndim == 2:
                    rows = [v.squeeze(0) for v in values]
                    return torch.nn.utils.rnn.pad_sequence(rows, batch_first=True,
                        padding_value=self.pad_id if key == "input_ids" else 0)
                return torch.cat(values)
            raise TypeError(f"Unsupported cached input type: {type(first)}")
        return merge(batch)


def precompute_inputs(dataset, collate, cache, cfg):
    if getattr(dataset, "perturb_prob", 0) > 0:
        return dataset, collate
    if hasattr(dataset, "records"):
        identity = record_key(dataset.records)
    else:
        identity = fingerprint(getattr(dataset, "pairs", None), getattr(dataset, "samples", None))
    tokenizer = collate.tokenizer
    key = fingerprint(identity, collate.__class__.__name__, getattr(collate, "max_length", 128),
                      tokenizer.get_vocab(), tokenizer.special_tokens_map,
                      code_versions("datasets/tokenized.py", "training/trainer.py", "datasets/prepare.py"),
                      dependency_versions())
    items = []
    size = cfg.data.preprocessing_shard_size
    for start in tqdm(range(0, len(dataset), size), desc="Precompute tokenized inputs", unit="shard"):
        end = min(start + size, len(dataset))
        def build(folder):
            outputs = [collate([dataset[i]]) for i in range(start, end)]
            torch.save(outputs, folder / "inputs.pt")
        folder = cache.get("preprocessing/tokenized", fingerprint(key, start, end), build)
        items.extend(torch.load(folder / "inputs.pt", weights_only=True))
    return InputDataset(items), MergeInputs(tokenizer.pad_token_id or 0)

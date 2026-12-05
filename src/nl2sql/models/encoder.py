"""Shared Transformer encoder loading and compatible legacy weight transfer."""
from pathlib import Path
import torch
from transformers import AutoConfig,AutoModel,PretrainedConfig
from nl2sql.utils.hf_compat import load_tokenizer


def load_backbone(source):
    # A configured pretrained source must contain weights. Config-only random
    # initialization is reserved for explicit model construction in tests and IR
    # artifact reconstruction, never a silent fallback in the training pipeline.
    raw, _ = PretrainedConfig.get_config_dict(source)
    if raw.get("model_type"):
        config = AutoConfig.from_pretrained(source)
    else:
        # This published BERT archive predates model_type. Recognize its exact
        # identity (or an explicit BERT architecture), never infer arbitrary
        # models from hidden sizes or silently use random weights.
        legacy_bert = str(source) == "prajjwal1/bert-tiny" or "models--prajjwal1--bert-tiny" in Path(source).parts
        explicit_bert = raw.get("architectures") == ["BertModel"]
        if not (legacy_bert or explicit_bert):
            raise ValueError("Encoder config lacks model_type; supply explicit architecture metadata")
        config = AutoConfig.for_model("bert", **raw)
    return AutoModel.from_pretrained(source, config=config)


def load_legacy_encoder(path):
    path=Path(path)
    tokenizer=load_tokenizer(str(path))
    encoder=AutoModel.from_config(AutoConfig.from_pretrained(path))
    encoder.resize_token_embeddings(len(tokenizer))
    state=torch.load(path/"linker_weights.pt",map_location="cpu",weights_only=True)
    state={name[len("encoder."):]:value for name,value in state.items() if name.startswith("encoder.")}
    encoder.load_state_dict(state,strict=True)
    return encoder,tokenizer

"""Shared utilities: config loading, tokenizer, chat format, seeding, checkpoint IO."""
from __future__ import annotations

import copy
import json
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import tiktoken
import torch
import yaml

# ---------------------------------------------------------------- config

def deep_merge(a: dict, b: dict) -> dict:
    """Recursive merge; a dict containing `_replace: true` replaces instead of merging."""
    out = copy.deepcopy(a)
    for k, v in b.items():
        if isinstance(v, dict) and v.get("_replace"):
            out[k] = {kk: copy.deepcopy(vv) for kk, vv in v.items() if kk != "_replace"}
        elif isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _set_dotted(cfg: dict, key: str, value: str) -> None:
    node = cfg
    *parents, leaf = key.split(".")
    for p in parents:
        node = node.setdefault(p, {})
    node[leaf] = yaml.safe_load(value)


def load_config(paths: list[str], overrides: list[str] | None = None) -> dict:
    """Merge YAML files left->right, then apply `a.b.c=value` overrides."""
    cfg: dict[str, Any] = {}
    for p in paths:
        with open(p) as f:
            cfg = deep_merge(cfg, yaml.safe_load(f) or {})
    for ov in overrides or []:
        k, v = ov.split("=", 1)
        _set_dotted(cfg, k, v)
    if "run_name" not in cfg:
        raise ValueError("config must define run_name (set it in the variant file)")
    return cfg


def add_config_args(parser) -> None:
    parser.add_argument("--config", nargs="+", required=True, help="YAML files, merged in order")
    parser.add_argument("--set", nargs="*", default=[], help="dotted overrides, e.g. pretrain.lr=3e-4")


def run_dir(cfg: dict) -> Path:
    d = Path(cfg.get("runs_root", "runs")) / cfg["run_name"]
    d.mkdir(parents=True, exist_ok=True)
    return d


def data_dir(cfg: dict) -> Path:
    d = Path(cfg.get("data_root", "data")) / cfg["run_name"]
    d.mkdir(parents=True, exist_ok=True)
    return d


def save_json(obj: Any, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def read_jsonl(path: str | Path):
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def write_jsonl(rows, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------- tokenizer / chat format
# GPT-2 BPE (50257 tokens, fits in uint16). Chat roles are plain-text markers so the
# same tokenizer is used unchanged across pretraining, SFT, DPO and eval.

_ENC = None


def get_tokenizer():
    global _ENC
    if _ENC is None:
        _ENC = tiktoken.get_encoding("gpt2")
    return _ENC


EOT = 50256
USER_TAG = "<|user|>\n"
ASSISTANT_TAG = "\n<|assistant|>\n"


def chat_prompt(prompt: str) -> str:
    return f"{USER_TAG}{prompt.strip()}{ASSISTANT_TAG}"


def encode_chat(prompt: str, response: str, max_len: int):
    """Return (ids, loss_mask) with loss only on the response (+EOT)."""
    enc = get_tokenizer()
    p = enc.encode_ordinary(chat_prompt(prompt))
    r = enc.encode_ordinary(response.strip()) + [EOT]
    if len(p) > max_len // 2:  # keep the tail of very long prompts
        p = p[-(max_len // 2):]
    ids = (p + r)[:max_len]
    mask = ([0] * len(p) + [1] * len(r))[:max_len]
    return ids, mask


# ---------------------------------------------------------------- checkpoints

def save_checkpoint(path: str | Path, model, model_cfg: dict, extra: dict | None = None) -> None:
    raw = model.module if hasattr(model, "module") else model
    raw = getattr(raw, "_orig_mod", raw)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": raw.state_dict(), "model_cfg": model_cfg, **(extra or {})}, path)


def load_model(path: str | Path, device: str = "cuda"):
    from .model import GPT, ModelConfig

    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = GPT(ModelConfig(**ck["model_cfg"]))
    model.load_state_dict(ck["model"])
    return model.to(device), ck


def device_and_dtype():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if dev == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
    return dev, dtype


def env_rank():
    return int(os.environ.get("RANK", 0)), int(os.environ.get("LOCAL_RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))

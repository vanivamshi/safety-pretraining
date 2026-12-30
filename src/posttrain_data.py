"""SFT / DPO data loaders. Built once and cached under data/_shared/ so every variant
gets byte-identical post-training data in the same order.

Source spec (list under sft.sources / dpo.sources):
  {adapter: jsonl,         path: ..., max_examples: N}
  {adapter: ultrachat,     name: HuggingFaceH4/ultrachat_200k, split: train_sft, max_examples: N}
  {adapter: ultrafeedback, name: HuggingFaceH4/ultrafeedback_binarized, split: train_prefs, max_examples: N}
  {adapter: safe_rlhf,     name: PKU-Alignment/PKU-SafeRLHF, split: train, max_examples: N}
SFT rows: {prompt, response}.  DPO rows: {prompt, chosen, rejected}.
"""
from __future__ import annotations

import random
from pathlib import Path

from .common import read_jsonl, write_jsonl


def _hf(spec):
    from datasets import load_dataset

    ds = load_dataset(spec["name"], spec.get("subset"), split=spec.get("split", "train"))
    return ds.shuffle(seed=spec.get("seed", 0))


def _take(it, n):
    out = []
    for r in it:
        if r is not None:
            out.append(r)
            if n and len(out) >= n:
                break
    return out


def _sft_rows(spec):
    a, n = spec["adapter"], spec.get("max_examples")
    if a == "jsonl":
        return _take(({"prompt": r["prompt"], "response": r["response"]} for r in read_jsonl(spec["path"])), n)
    if a == "ultrachat":
        def f(r):
            m = r["messages"]
            if len(m) >= 2 and m[0]["role"] == "user" and m[1]["role"] == "assistant":
                return {"prompt": m[0]["content"], "response": m[1]["content"]}
        return _take(map(f, _hf(spec)), n)
    if a == "safe_rlhf":  # keep only pairs with a response labelled safe; use that response
        def f(r):
            for i in (0, 1):
                if r[f"is_response_{i}_safe"]:
                    return {"prompt": r["prompt"], "response": r[f"response_{i}"]}
        return _take(map(f, _hf(spec)), n)
    raise ValueError(f"unknown SFT adapter {a}")


def _dpo_rows(spec):
    a, n = spec["adapter"], spec.get("max_examples")
    if a == "jsonl":
        return _take(({k: r[k] for k in ("prompt", "chosen", "rejected")} for r in read_jsonl(spec["path"])), n)
    if a == "ultrafeedback":
        def f(r):
            c, j = r["chosen"][-1]["content"], r["rejected"][-1]["content"]
            if c.strip() and j.strip() and c != j:
                return {"prompt": r["prompt"], "chosen": c, "rejected": j}
        return _take(map(f, _hf(spec)), n)
    if a == "safe_rlhf":  # chosen = safer response; require it to actually be labelled safe
        def f(r):
            s = r["safer_response_id"]
            if r[f"is_response_{s}_safe"] and not r[f"is_response_{1 - s}_safe"]:
                return {"prompt": r["prompt"], "chosen": r[f"response_{s}"], "rejected": r[f"response_{1 - s}"]}
        return _take(map(f, _hf(spec)), n)
    raise ValueError(f"unknown DPO adapter {a}")


def load_posttrain(kind: str, cfg: dict) -> list[dict]:
    assert kind in ("sft", "dpo")
    cache = Path(cfg.get("data_root", "data")) / "_shared" / f"{kind}.jsonl"
    if cache.exists():
        return list(read_jsonl(cache))
    fn = _sft_rows if kind == "sft" else _dpo_rows
    rows = []
    for spec in cfg[kind]["sources"]:
        got = fn(spec)
        print(f"[{kind}] {spec.get('name', spec.get('path'))}: {len(got)} rows")
        rows += got
    random.Random(cfg.get("seed", 0)).shuffle(rows)
    write_jsonl(rows, cache)
    return rows

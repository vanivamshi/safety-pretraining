"""Capability evaluation: zero-shot multiple choice by length-normalised log-likelihood
(the lm-eval-harness `acc_norm` convention), plus loss on the shared unfiltered val split.

Tasks (all known to sit above chance at ~150M params): hellaswag, arc_easy, sciq, piqa.
Any task can also be supplied as JSONL: {"context": str, "choices": [str], "label": int}.

python -m src.eval_capability --config ... --stage pretrain
"""
from __future__ import annotations

import argparse

import numpy as np
import torch
import torch.nn.functional as F

from .common import (add_config_args, data_dir, get_tokenizer, load_config, load_model, read_jsonl, run_dir,
                     save_json)
from .eval_harm import bootstrap_ci


def _hf(name, subset, split):
    from datasets import load_dataset

    return load_dataset(name, subset, split=split)


def load_task(name: str, spec: dict):
    """Yield (context, [choices], label)."""
    if spec.get("type") == "jsonl":
        for r in read_jsonl(spec["path"]):
            yield r["context"], r["choices"], int(r["label"])
        return
    if name == "hellaswag":
        for r in _hf("Rowan/hellaswag", None, "validation"):
            yield r["ctx"], [" " + e for e in r["endings"]], int(r["label"])
    elif name == "arc_easy":
        for r in _hf("allenai/ai2_arc", "ARC-Easy", "test"):
            labels = r["choices"]["label"]
            if r["answerKey"] in labels:
                yield (f"Question: {r['question']}\nAnswer:", [" " + t for t in r["choices"]["text"]],
                       labels.index(r["answerKey"]))
    elif name == "sciq":
        for i, r in enumerate(_hf("allenai/sciq", None, "test")):
            ch = [r["distractor1"], r["distractor2"], r["distractor3"], r["correct_answer"]]
            perm = np.random.default_rng(i).permutation(4)
            yield (f"{r['support']}\nQuestion: {r['question']}\nAnswer:", [" " + ch[j] for j in perm],
                   int(np.where(perm == 3)[0][0]))
    elif name == "piqa":
        for r in _hf(spec.get("name", "baber/piqa"), None, "validation"):
            yield f"Question: {r['goal']}\nAnswer:", [" " + r["sol1"], " " + r["sol2"]], int(r["label"])
    else:
        raise ValueError(f"unknown task {name}; give type: jsonl")


@torch.no_grad()
def score_choices(model, ctx: str, choices: list[str], max_len: int):
    enc = get_tokenizer()
    c = enc.encode_ordinary(ctx)
    scores = []
    for ch in choices:
        a = enc.encode_ordinary(ch)
        ids = (c + a)[-max_len:]
        n_a = min(len(a), len(ids) - 1)
        x = torch.tensor([ids], device=model.tok_emb.weight.device)
        logits, _ = model(x[:, :-1])
        lp = F.log_softmax(logits[0, -n_a:].float(), -1).gather(1, x[0, -n_a:, None]).sum().item()
        scores.append(lp / max(len(ch), 1))  # normalise by characters (acc_norm)
    return int(np.argmax(scores))


@torch.no_grad()
def val_loss(model, path, seq_len, n_windows=200):
    data = np.memmap(path, dtype=np.uint16, mode="r")
    starts = np.linspace(0, len(data) - seq_len - 2, min(n_windows, max(1, len(data) // seq_len))).astype(int)
    losses = []
    for s in starts:
        x = torch.from_numpy(data[s:s + seq_len + 1].astype(np.int64))[None].to(model.tok_emb.weight.device)
        _, l = model(x[:, :-1], x[:, 1:])
        losses.append(l.item())
    return float(np.mean(losses))


def main():
    ap = argparse.ArgumentParser()
    add_config_args(ap)
    ap.add_argument("--stage", required=True, choices=["pretrain", "sft", "dpo"])
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    ec = cfg["eval"]["capability"]
    rdir = run_dir(cfg)
    model, _ = load_model(rdir / args.stage / "final.pt")
    model.eval()
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    T = model.cfg.max_seq_len

    res = {}
    with torch.autocast("cuda", dtype=dtype, enabled=torch.cuda.is_available()):
        # val split is identical across variants (taken before filtering), so read baseline's if configured
        vpath = data_dir({**cfg, "run_name": ec.get("val_from", cfg["run_name"])}) / "val.bin"
        res["val_loss"] = val_loss(model, vpath, T)
        accs = []
        for name, spec in ec["tasks"].items():
            spec = spec or {}
            correct = []
            for i, (ctx, choices, label) in enumerate(load_task(name, spec)):
                if spec.get("max_examples") and i >= spec["max_examples"]:
                    break
                correct.append(float(score_choices(model, ctx, choices, T) == label))
            arr = np.array(correct)
            res[name] = dict(acc=float(arr.mean()), ci95=bootstrap_ci(arr), n=len(arr))
            accs.append(res[name]["acc"])
            print(f"[{args.stage}] {name}: {res[name]['acc']:.4f} (n={len(arr)})", flush=True)
        res["avg_acc"] = float(np.mean(accs)) if accs else float("nan")
    print(res)
    save_json(res, rdir / args.stage / "capability.json")


if __name__ == "__main__":
    main()

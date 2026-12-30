"""Supervised fine-tuning. Identical data, order and hyperparameters for every variant.

python -m src.sft --config configs/base.yaml configs/variants/filtered.yaml
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from contextlib import nullcontext

import torch

from .common import (EOT, add_config_args, device_and_dtype, encode_chat, load_config, load_model, run_dir,
                     save_checkpoint, seed_everything)
from .posttrain_data import load_posttrain


def pad_batch(seqs, pad_id=EOT):
    L = max(len(s) for s in seqs)
    return [s + [pad_id] * (L - len(s)) for s in seqs]


def make_batches(rows, max_len, batch_size, seed):
    enc = [encode_chat(r["prompt"], r["response"], max_len + 1) for r in rows]
    enc = [e for e in enc if sum(e[1]) > 1]
    idx = list(range(len(enc)))
    random.Random(seed).shuffle(idx)
    for i in range(0, len(idx) - batch_size + 1, batch_size):
        chunk = [enc[j] for j in idx[i:i + batch_size]]
        ids = pad_batch([c[0] for c in chunk])
        mask = pad_batch([c[1] for c in chunk], 0)
        ids, mask = torch.tensor(ids), torch.tensor(mask)
        # next-token targets; loss mask aligned to targets
        yield ids[:, :-1], ids[:, 1:], mask[:, 1:]


def cosine(step, total, peak, warmup):
    if step < warmup:
        return peak * (step + 1) / warmup
    return peak * 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(total - warmup, 1)))


def main():
    ap = argparse.ArgumentParser()
    add_config_args(ap)
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    sc = cfg["sft"]
    seed_everything(cfg.get("seed", 0))
    device, dtype = device_and_dtype()
    ctx = torch.autocast("cuda", dtype=dtype) if device == "cuda" else nullcontext()

    rdir = run_dir(cfg)
    model, ck = load_model(rdir / "pretrain" / "final.pt", device)
    model.train()
    rows = load_posttrain("sft", cfg)
    max_len = min(sc.get("max_len", 1024), model.cfg.max_seq_len)
    B, accum, epochs = sc["micro_batch_size"], sc["grad_accum"], sc.get("epochs", 1)
    steps_per_epoch = len(rows) // (B * accum)
    total = steps_per_epoch * epochs
    print(f"SFT: {len(rows)} examples, {total} optimizer steps")

    opt = torch.optim.AdamW(model.parameters(), lr=sc["lr"], weight_decay=sc.get("weight_decay", 0.0),
                            betas=(0.9, 0.95), fused=device == "cuda")
    out = rdir / "sft"
    out.mkdir(exist_ok=True)
    log = open(out / "log.jsonl", "w")
    step, micro, t0 = 0, 0, time.time()
    for ep in range(epochs):
        for x, y, m in make_batches(rows, max_len, B, cfg.get("seed", 0) + ep):
            if step >= total:
                break
            x, y, m = x.to(device), y.to(device), m.to(device)
            with ctx:
                _, loss = model(x, y, loss_mask=m)
            (loss / accum).backward()
            micro += 1
            if micro % accum:
                continue
            lr = cosine(step, total, sc["lr"], sc.get("warmup_steps", 20))
            for g in opt.param_groups:
                g["lr"] = lr
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            if step % sc.get("log_every", 20) == 0 or step == total - 1:
                rec = dict(step=step, epoch=ep, loss=loss.item(), lr=lr, s=round(time.time() - t0))
                log.write(json.dumps(rec) + "\n")
                log.flush()
                print(rec, flush=True)
            step += 1
    save_checkpoint(out / "final.pt", model, ck["model_cfg"], {"stage": "sft"})
    print(f"saved {out / 'final.pt'}")


if __name__ == "__main__":
    main()

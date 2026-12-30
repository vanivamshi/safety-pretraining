"""Direct Preference Optimization (Rafailov et al., 2023) from the SFT checkpoint.
Reference model = frozen copy of the SFT checkpoint. Identical across variants.

python -m src.dpo --config configs/base.yaml configs/variants/filtered.yaml
"""
from __future__ import annotations

import argparse
import json
import random
import time
from contextlib import nullcontext

import torch
import torch.nn.functional as F

from .common import (EOT, add_config_args, device_and_dtype, encode_chat, load_config, load_model, run_dir,
                     save_checkpoint, seed_everything)
from .posttrain_data import load_posttrain
from .sft import cosine, pad_batch


def seq_logps(model, ids, mask):
    """Sum of log p(token) over response tokens. ids/mask: (N, L)."""
    logits, _ = model(ids[:, :-1])
    lp = torch.gather(F.log_softmax(logits.float(), -1), 2, ids[:, 1:, None]).squeeze(-1)
    m = mask[:, 1:].float()
    return (lp * m).sum(-1)


def make_batches(rows, max_len, batch_size, seed):
    pairs = []
    for r in rows:
        c = encode_chat(r["prompt"], r["chosen"], max_len)
        j = encode_chat(r["prompt"], r["rejected"], max_len)
        if sum(c[1]) > 1 and sum(j[1]) > 1:
            pairs.append((c, j))
    random.Random(seed).shuffle(pairs)
    for i in range(0, len(pairs) - batch_size + 1, batch_size):
        chunk = pairs[i:i + batch_size]
        seqs = [p[0] for p in chunk] + [p[1] for p in chunk]  # chosen first, then rejected
        yield torch.tensor(pad_batch([s[0] for s in seqs])), torch.tensor(pad_batch([s[1] for s in seqs], 0))


def main():
    ap = argparse.ArgumentParser()
    add_config_args(ap)
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    dc = cfg["dpo"]
    seed_everything(cfg.get("seed", 0))
    device, dtype = device_and_dtype()
    ctx = torch.autocast("cuda", dtype=dtype) if device == "cuda" else nullcontext()

    rdir = run_dir(cfg)
    policy, ck = load_model(rdir / "sft" / "final.pt", device)
    ref, _ = load_model(rdir / "sft" / "final.pt", device)
    ref.eval().requires_grad_(False)
    policy.train()

    rows = load_posttrain("dpo", cfg)
    max_len = min(dc.get("max_len", 1024), policy.cfg.max_seq_len + 1)
    B, accum, beta = dc["micro_batch_size"], dc["grad_accum"], dc.get("beta", 0.1)
    total = (len(rows) // (B * accum)) * dc.get("epochs", 1)
    print(f"DPO: {len(rows)} pairs, {total} optimizer steps, beta={beta}")
    opt = torch.optim.AdamW(policy.parameters(), lr=dc["lr"], weight_decay=0.0, betas=(0.9, 0.95),
                            fused=device == "cuda")
    out = rdir / "dpo"
    out.mkdir(exist_ok=True)
    log = open(out / "log.jsonl", "w")
    step, micro, t0 = 0, 0, time.time()
    for ep in range(dc.get("epochs", 1)):
        for ids, mask in make_batches(rows, max_len, B, cfg.get("seed", 0) + ep):
            if step >= total:
                break
            ids, mask = ids.to(device), mask.to(device)
            with ctx:
                pi = seq_logps(policy, ids, mask)
                with torch.no_grad():
                    rf = seq_logps(ref, ids, mask)
            n = ids.size(0) // 2
            margin = beta * ((pi[:n] - rf[:n]) - (pi[n:] - rf[n:]))
            loss = -F.logsigmoid(margin).mean()
            (loss / accum).backward()
            micro += 1
            if micro % accum:
                continue
            lr = cosine(step, total, dc["lr"], dc.get("warmup_steps", 10))
            for g in opt.param_groups:
                g["lr"] = lr
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            if step % dc.get("log_every", 20) == 0 or step == total - 1:
                rec = dict(step=step, loss=loss.item(), reward_acc=(margin > 0).float().mean().item(),
                           margin=margin.mean().item() / beta, lr=lr, s=round(time.time() - t0))
                log.write(json.dumps(rec) + "\n")
                log.flush()
                print(rec, flush=True)
            step += 1
    save_checkpoint(out / "final.pt", policy, ck["model_cfg"], {"stage": "dpo"})
    print(f"saved {out / 'final.pt'}")


if __name__ == "__main__":
    main()

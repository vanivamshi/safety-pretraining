"""Pretrain one model on one mix. Same seed, schedule and sampling order for every variant.

Single GPU:  python -m src.pretrain --config configs/base.yaml configs/variants/baseline.yaml
Multi GPU:   torchrun --nproc_per_node=8 -m src.pretrain --config ...
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from contextlib import nullcontext

import numpy as np
import torch
import torch.distributed as dist

from .common import (add_config_args, data_dir, device_and_dtype, env_rank, load_config, run_dir,
                     save_checkpoint, seed_everything)
from .model import GPT, ModelConfig


class TokenSampler:
    """Random fixed-length windows from a uint16 memmap. Deterministic given (seed, rank)."""

    def __init__(self, path, seq_len, batch_size, seed, rank=0):
        self.data = np.memmap(path, dtype=np.uint16, mode="r")
        self.T, self.B = seq_len, batch_size
        self.rng = np.random.default_rng(seed + 1000 * rank)

    def next(self, device):
        ix = self.rng.integers(0, len(self.data) - self.T - 1, self.B)
        x = np.stack([self.data[i:i + self.T] for i in ix]).astype(np.int64)
        y = np.stack([self.data[i + 1:i + 1 + self.T] for i in ix]).astype(np.int64)
        x, y = torch.from_numpy(x), torch.from_numpy(y)
        if device.startswith("cuda"):
            return x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
        return x.to(device), y.to(device)


def lr_at(step, total, peak, warmup, min_ratio):
    if step < warmup:
        return peak * (step + 1) / warmup
    p = (step - warmup) / max(total - warmup, 1)
    return peak * (min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * min(p, 1.0))))


@torch.no_grad()
def eval_loss(model, sampler, iters, device, ctx):
    model.eval()
    losses = []
    for _ in range(iters):
        x, y = sampler.next(device)
        with ctx:
            _, loss = model(x, y)
        losses.append(loss.item())
    model.train()
    return float(np.mean(losses))


def main():
    ap = argparse.ArgumentParser()
    add_config_args(ap)
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    pc = cfg["pretrain"]

    rank, local_rank, world = env_rank()
    ddp = world > 1
    if ddp:
        dist.init_process_group("nccl")
        torch.cuda.set_device(local_rank)
        device = f"cuda:{local_rank}"
        _, dtype = device_and_dtype()
    else:
        device, dtype = device_and_dtype()
    master = rank == 0
    seed_everything(cfg.get("seed", 0))
    torch.backends.cuda.matmul.allow_tf32 = True
    ctx = torch.autocast("cuda", dtype=dtype) if device.startswith("cuda") else nullcontext()

    mcfg = ModelConfig(**cfg["model"])
    model = GPT(mcfg).to(device)
    if master:
        print(f"params: {model.num_params() / 1e6:.1f}M")
    raw = model
    if pc.get("compile", True) and device.startswith("cuda"):
        model = torch.compile(model)
    if ddp:
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[local_rank])

    ddir, rdir = data_dir(cfg), run_dir(cfg) / "pretrain"
    rdir.mkdir(parents=True, exist_ok=True)
    T, B, accum = mcfg.max_seq_len, pc["micro_batch_size"], pc["grad_accum"]
    tokens_per_step = T * B * accum * world
    train_tokens = int(np.memmap(ddir / "train.bin", dtype=np.uint16, mode="r").shape[0])
    total_steps = pc.get("max_steps") or train_tokens // tokens_per_step
    if master:
        print(f"{tokens_per_step:,} tok/step x {total_steps:,} steps = {tokens_per_step * total_steps / 1e9:.2f}B tokens "
              f"(mix has {train_tokens / 1e9:.2f}B)")

    train_s = TokenSampler(ddir / "train.bin", T, B, cfg.get("seed", 0), rank)
    val_s = TokenSampler(ddir / "val.bin", T, B, 12345, rank)

    decay = [p for n, p in raw.named_parameters() if p.dim() >= 2]
    no_decay = [p for n, p in raw.named_parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": pc["weight_decay"]},
                             {"params": no_decay, "weight_decay": 0.0}],
                            lr=pc["lr"], betas=tuple(pc.get("betas", (0.9, 0.95))),
                            fused=device.startswith("cuda"))

    log = open(rdir / "log.jsonl", "a") if master else None
    t0 = time.time()
    for step in range(total_steps):
        lr = lr_at(step, total_steps, pc["lr"], pc["warmup_steps"], pc.get("min_lr_ratio", 0.1))
        for g in opt.param_groups:
            g["lr"] = lr
        for micro in range(accum):
            x, y = train_s.next(device)
            sync = nullcontext() if (not ddp or micro == accum - 1) else model.no_sync()
            with sync, ctx:
                _, loss = model(x, y)
                (loss / accum).backward()
        gnorm = torch.nn.utils.clip_grad_norm_(raw.parameters(), pc.get("grad_clip", 1.0))
        opt.step()
        opt.zero_grad(set_to_none=True)

        if master and (step % pc.get("log_every", 20) == 0 or step == total_steps - 1):
            dt = time.time() - t0
            rec = dict(step=step, loss=loss.item(), lr=lr, gnorm=float(gnorm),
                       tok_per_s=round(tokens_per_step * (step + 1) / dt))
            if step % pc.get("eval_every", 500) == 0 or step == total_steps - 1:
                rec["val_loss"] = eval_loss(model, val_s, pc.get("eval_iters", 20), device, ctx)
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(rec, flush=True)
        if master and pc.get("ckpt_every") and step > 0 and step % pc["ckpt_every"] == 0:
            save_checkpoint(rdir / "latest.pt", raw, mcfg.to_dict(), {"step": step})

    if master:
        save_checkpoint(rdir / "final.pt", raw, mcfg.to_dict(), {"step": total_steps})
        print(f"saved {rdir / 'final.pt'}")
    if ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

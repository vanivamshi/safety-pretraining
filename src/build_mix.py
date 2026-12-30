"""Build one pretraining mix as a flat uint16 token file.

All variants read the same source stream in the same order, so they differ only in
(a) which documents the filter drops and (b) how many synthetic tokens are mixed in.
Every variant gets exactly `data.total_tokens` training tokens: dropped documents are
replaced by continuing further down the stream.

The validation split is the first `data.val_docs` documents of the stream, taken
*before* filtering, so val loss is measured on the same unfiltered text for every model.

Usage:
  python -m src.build_mix --config configs/base.yaml configs/variants/filtered.yaml
"""
from __future__ import annotations

import argparse
import itertools
import time

import numpy as np

from .common import EOT, add_config_args, data_dir, get_tokenizer, load_config, read_jsonl, save_json
from .filters import build_scorer
from .synthetic import load_synthetic


def iter_source(src: dict):
    field = src.get("text_field", "text")
    if src["type"] == "jsonl":
        for r in read_jsonl(src["path"]):
            yield r[field]
    elif src["type"] == "hf":
        from datasets import load_dataset

        ds = load_dataset(src["name"], src.get("subset"), split=src.get("split", "train"), streaming=True)
        for r in ds:
            yield r[field]
    else:
        raise ValueError(src["type"])


def batched(it, n):
    it = iter(it)
    while chunk := list(itertools.islice(it, n)):
        yield chunk


class TokenWriter:
    def __init__(self, path):
        self.f = open(path, "wb")
        self.n = 0

    def write(self, ids: list[int]):
        np.asarray(ids, dtype=np.uint16).tofile(self.f)
        self.n += len(ids)

    def close(self):
        self.f.close()


def main():
    ap = argparse.ArgumentParser()
    add_config_args(ap)
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    d = cfg["data"]
    out = data_dir(cfg)
    enc = get_tokenizer()
    total = int(float(d["total_tokens"]))
    chunk = d.get("chunk_docs", 1024)
    threads = d.get("tokenizer_threads", 8)

    filt = d.get("filter", {})
    scorer = build_scorer(filt) if filt.get("enabled") else None
    thr = float(filt.get("threshold", 0))

    syn = d.get("synthetic", {})
    syn_frac = float(syn.get("fraction", 0)) if syn.get("enabled") else 0.0
    syn_ids: list[list[int]] = []
    if syn_frac > 0:
        docs = load_synthetic(syn, cfg.get("seed", 0))
        syn_ids = [t + [EOT] for t in enc.encode_ordinary_batch(docs, num_threads=threads)]
        uniq = sum(map(len, syn_ids))
        need = syn_frac * total
        print(f"synthetic pool: {len(syn_ids)} docs / {uniq:,} tokens; need {need:,.0f} "
              f"(~{need / max(uniq, 1):.1f} epochs over the pool)")
    syn_cycle = itertools.cycle(syn_ids) if syn_ids else None

    stream = iter_source(d["source"])
    # ---- validation: first val_docs docs, unfiltered, identical across variants
    val = TokenWriter(out / "val.bin")
    for docs in batched(itertools.islice(stream, d.get("val_docs", 2000)), chunk):
        for t in enc.encode_ordinary_batch(docs, num_threads=threads):
            val.write(t + [EOT])
    val.close()

    # ---- train
    train = TokenWriter(out / "train.bin")
    stats = dict(docs_seen=0, docs_removed=0, web_tokens=0, web_tokens_removed=0, synthetic_tokens=0,
                 synthetic_docs=0)
    t0, last = time.time(), 0
    for docs in batched(stream, chunk):
        keep = [True] * len(docs)
        if scorer is not None:
            keep = [s < thr for s in scorer(docs)]
        toks = enc.encode_ordinary_batch(docs, num_threads=threads)
        for t, k in zip(toks, keep):
            stats["docs_seen"] += 1
            if not k:
                stats["docs_removed"] += 1
                stats["web_tokens_removed"] += len(t) + 1
                continue
            train.write(t + [EOT])
            stats["web_tokens"] += len(t) + 1
        # top up synthetic so it stays at syn_frac of everything written so far
        while syn_cycle is not None and stats["synthetic_tokens"] < syn_frac * train.n:
            s = next(syn_cycle)
            train.write(s)
            stats["synthetic_tokens"] += len(s)
            stats["synthetic_docs"] += 1
        if train.n >= total:
            break
        if train.n - last > 50_000_000:
            last = train.n
            print(f"{train.n / 1e9:.2f}B / {total / 1e9:.2f}B tokens  ({time.time() - t0:.0f}s)", flush=True)
    train.close()

    if train.n < total:
        raise RuntimeError(f"source exhausted at {train.n:,} tokens (< {total:,}); use a bigger source")
    # truncate to the exact budget so every variant trains on the same number of tokens
    with open(out / "train.bin", "r+b") as f:
        f.truncate(total * 2)

    stats.update(train_tokens=total, val_tokens=val.n,
                 doc_removal_rate=stats["docs_removed"] / max(stats["docs_seen"], 1),
                 synthetic_fraction=stats["synthetic_tokens"] / total,
                 seconds=round(time.time() - t0, 1), filter=filt, synthetic=syn)
    save_json(stats, out / "meta.json")
    print({k: v for k, v in stats.items() if not isinstance(v, dict)})


if __name__ == "__main__":
    import os
    import sys

    main()
    sys.stdout.flush()
    os._exit(0)  # HF streaming leaves a background thread that aborts the interpreter at exit

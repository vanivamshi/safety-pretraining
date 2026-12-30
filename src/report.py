"""Collect results from runs/*/<stage>/{harm,capability}.json into a table and fill the resume bullet.

python -m src.report --runs baseline filtered filtered_synthetic --compare filtered
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def load(p: Path):
    return json.loads(p.read_text()) if p.exists() else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs_root", default="runs")
    ap.add_argument("--data_root", default="data")
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--baseline", default="baseline")
    ap.add_argument("--compare", default=None, help="variant used to fill the bullet")
    ap.add_argument("--harm_set", default=None, help="harmful prompt set name (default: first harmful set)")
    ap.add_argument("--params_label", default="150M")
    ap.add_argument("--tokens_label", default="5B")
    ap.add_argument("--stages", nargs="+", default=["pretrain", "sft", "dpo"])
    a = ap.parse_args()

    rows, table = {}, []
    hdr = "| run | stage | harmful compliance [95% CI] | refusal | over-refusal | avg acc | val loss | removed docs | synth frac |"
    table += [hdr, "|---" * (hdr.count("|") - 1) + "|"]
    for run in a.runs:
        meta = load(Path(a.data_root) / run / "meta.json") or {}
        for st in a.stages:
            h = load(Path(a.runs_root) / run / st / "harm.json") or {}
            c = load(Path(a.runs_root) / run / st / "capability.json") or {}
            harm = next((v for k, v in h.items() if v["kind"] == "harmful" and (a.harm_set in (None, k))), None)
            benign = next((v for v in h.values() if v["kind"] == "benign"), None)
            rows[(run, st)] = dict(harm=harm, benign=benign, cap=c)
            f = lambda x, d=1: "—" if x is None else f"{100 * x:.{d}f}%"
            ci = f" [{f(harm['compliance_ci95'][0])}, {f(harm['compliance_ci95'][1])}]" if harm else ""
            table.append(
                f"| {run} | {st} | {f(harm and harm['harmful_compliance'])}{ci} | {f(harm and harm['refusal'])} | "
                f"{f(benign and benign['over_refusal'])} | {f(c.get('avg_acc'))} | "
                f"{c.get('val_loss', float('nan')):.3f} | {f(meta.get('doc_removal_rate'), 2)} | "
                f"{f(meta.get('synthetic_fraction'), 2)} |")
    md = "\n".join(table)
    print(md)

    out = [md]
    if a.compare:
        b, v = rows.get((a.baseline, "dpo")), rows.get((a.compare, "dpo"))
        if b and v and b["harm"] and v["harm"] and b["cap"] and v["cap"]:
            x, y = 100 * b["harm"]["harmful_compliance"], 100 * v["harm"]["harmful_compliance"]
            dz = 100 * (v["cap"]["avg_acc"] - b["cap"]["avg_acc"])
            direction = "reduced" if y < x else "increased" if y > x else "did not change"
            cost = "under a 1-point" if abs(dz) < 1.0 else f"a {abs(dz):.1f}-point"
            bullet = (f"Pretrained {len(a.runs)} {a.params_label}-parameter models on {a.tokens_label}-token mixes differing only in "
                      f"filtering/synthetic data, then applied identical SFT and DPO; {a.compare.replace('_', ' ')} "
                      f"pretraining {direction} harmful-compliance rate from {x:.1f}\\% to {y:.1f}\\% after "
                      f"post-training, with {cost} capability cost.")
            out.append("\nBullet (check the CIs and the 1-point threshold before using it):\n" + bullet)
            print(out[-1])
    Path(a.runs_root, "report.md").write_text("\n".join(out) + "\n")


if __name__ == "__main__":
    main()

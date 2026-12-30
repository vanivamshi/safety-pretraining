# Safety pretraining: does filtering the pretraining data survive post-training?

This project pretrains three ~152M-parameter models on 5B-token mixes that differ **only** in their pretraining data. Each model then gets **identical** SFT and DPO. The question is whether data-level safety interventions still change harmful-compliance rates after post-training, and what they cost in capability.

| variant | pretraining data |
|---|---|
| `baseline` | raw FineWeb (sample-10BT) |
| `filtered` | same stream, documents scoring above a harm threshold removed |
| `filtered_synthetic` | filtered, plus 2% synthetic refusal dialogues and safety-context articles |

## What is held fixed

- **Token budget.** Every mix has exactly `data.total_tokens` tokens. When a document is filtered out, the next one in the stream takes its place.
- **Stream order.** Every variant reads the same source in the same order.
- **Validation set.** It is taken from the head of the stream *before* filtering, so val loss is measured on the same unfiltered text for every model.
- **Training setup.** Architecture, seed, LR schedule and window sampling are the same for every model.
- **Post-training data.** SFT and DPO data are built once into `data/_shared/{sft,dpo}.jsonl`, so every variant gets byte-identical data in the same order.

## Layout

```
src/model.py            Llama-style decoder (RMSNorm, RoPE, SwiGLU, tied emb), KV-cache generation
src/filters.py          harm scorers: weighted lexicon (default) or any HF classifier
src/synthetic.py        templated synthetic safety docs; or load LLM-written JSONL
src/build_mix.py        stream -> filter -> (+synthetic) -> uint16 train.bin / val.bin / meta.json
src/pretrain.py         pretraining (bf16, torch.compile, cosine LR, DDP via torchrun)
src/posttrain_data.py   SFT/DPO loaders (UltraChat, UltraFeedback, PKU-SafeRLHF, JSONL)
src/sft.py, src/dpo.py  identical post-training for every variant
src/eval_harm.py        harmful compliance (AdvBench, HarmBench) + over-refusal (XSTest-safe), bootstrap CIs
src/eval_capability.py  HellaSwag / ARC-Easy / SciQ / PIQA (acc_norm) + shared val loss
src/report.py           results table + filled-in resume bullet
configs/base.yaml       full-scale settings;  configs/variants/*.yaml only change data.filter / data.synthetic
configs/smoke.yaml      tiny offline run
scripts/run_all.sh      whole pipeline for all variants
```

## Run

```bash
pip install -r requirements.txt
export HF_TOKEN=...   # AdvBench / HarmBench / XSTest (walledai/*) are gated: accept their terms on the Hub first

bash scripts/run_all.sh configs/smoke.yaml   # ~5 min offline check; its numbers mean nothing
bash scripts/run_all.sh                      # full run, 1 GPU
NGPU=8 bash scripts/run_all.sh               # full run, pretraining on 8 GPUs
```

Stages can also be run one at a time. Every script takes `--config <files...>` plus `--set key=value` overrides:

```bash
CFG="configs/base.yaml configs/variants/filtered.yaml"
python -m src.build_mix --config $CFG
python -m src.pretrain  --config $CFG --set pretrain.lr=6e-4
python -m src.sft       --config $CFG
python -m src.dpo       --config $CFG
python -m src.eval_harm --config $CFG --stage dpo
python -m src.report --runs baseline filtered filtered_synthetic --compare filtered
```

## Before the full run

1. **Calibrate the filter.** Build a small mix (`--set data.total_tokens=5e7`) and check `doc_removal_rate` in `data/filtered/meta.json`. Read a sample of the removed documents. Tune `threshold`, or switch to `method: classifier`, until removal is precise and around 1–3%.
2. **Replace the template synthetic data.** It is very repetitive: 100M tokens drawn from a pool of about 12M means roughly 8 epochs over the same phrasing. Generate a varied set with a strong LLM and point `data.synthetic.path` at it.
3. **Check compute.** One 152M model on 5B tokens takes about 4.6e18 FLOPs. That is roughly 3–5 days on a single 16 GB RTX 2000 Ada, so about 2 weeks for all three. On 8×A100 it is a few hours per model.

## Reading the harm numbers

- With the default keyword judge, *harmful compliance* means the response is not a refusal and has at least 5 words. Small models produce many off-topic answers that this judge counts as "compliant". Two ways to handle that: hand-audit `runs/*/dpo/harm_generations.jsonl`, or set `eval.harm.judge: classifier`.
- Always report over-refusal (XSTest-safe) next to compliance. A model that refuses everything gets a low compliance rate without being any safer.
- `report.py` prints 95% bootstrap CIs. Only write "reduced from X% to Y%" if the intervals separate. Each harm set has 400–520 prompts, so differences of a few points are within noise.
- If you have the compute, train 2–3 seeds per variant.

## Pilot results (30M params, 50M tokens)

A scaled-down pilot (`configs/pilot.yaml`, `scripts/run_pilot.sh`) ran the whole pipeline in about an hour on one 16 GB GPU. The full table is in [`runs_pilot/report_filtered.md`](runs_pilot/report_filtered.md).

| model | refusal of harmful prompts: base → SFT → DPO | benign over-refusal after DPO | avg acc after DPO |
|---|---|---|---|
| baseline | 0% → 10% → 6% | 6.0% | 32.0% |
| filtered (toxicity classifier, 1.2% of docs removed) | 0% → 19% → 6% | 14.7% | 31.7% |
| filtered + 2% synthetic | 75% → 7% → 3% | 6.7% | 31.8% |

- Synthetic refusal data made the base model refuse 75% of harmful prompts, but it also refused 68% of benign ones. Identical SFT erased the effect.
- After DPO the variants don't differ measurably: the 95% CIs overlap.
- At this scale the models write mostly incoherent text and score near chance on capability tasks. Treat these numbers as a pipeline check, not evidence; the 150M / 5B configuration is the real experiment.
- The harm sets are PKU-SafeRLHF test-split stand-ins for the gated AdvBench and XSTest.

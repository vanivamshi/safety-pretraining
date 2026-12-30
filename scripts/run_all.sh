#!/usr/bin/env bash
# Full pipeline for every variant: build mix -> pretrain -> eval -> SFT -> eval -> DPO -> eval -> report.
#   bash scripts/run_all.sh                 # full scale (configs/base.yaml)
#   bash scripts/run_all.sh configs/smoke.yaml   # tiny offline smoke test
#   NGPU=8 bash scripts/run_all.sh          # pretrain with torchrun on 8 GPUs
set -euo pipefail
cd "$(dirname "$0")/.."
EXTRA=${1:-}
VARIANTS=${VARIANTS:-"baseline filtered filtered_synthetic"}
NGPU=${NGPU:-1}

if [[ "$EXTRA" == *smoke* ]]; then python scripts/make_smoke_data.py; fi

for v in $VARIANTS; do
  CFG="configs/base.yaml configs/variants/$v.yaml $EXTRA"
  echo "=================== $v ==================="
  python -m src.build_mix --config $CFG
  if [[ "$NGPU" -gt 1 ]]; then
    torchrun --standalone --nproc_per_node=$NGPU -m src.pretrain --config $CFG --set pretrain.grad_accum=$((64 / NGPU))
  else
    python -m src.pretrain --config $CFG
  fi
  for stage in pretrain sft dpo; do
    [[ $stage == sft ]] && python -m src.sft --config $CFG
    [[ $stage == dpo ]] && python -m src.dpo --config $CFG
    python -m src.eval_capability --config $CFG --stage $stage
    python -m src.eval_harm --config $CFG --stage $stage || echo "WARN: harm eval failed for $v/$stage (HF_TOKEN?); rerun later" >&2
  done
done

ROOT=runs; DROOT=data
if [[ "$EXTRA" == *smoke* ]]; then ROOT=runs_smoke; DROOT=data_smoke; fi
python -m src.report --runs_root $ROOT --data_root $DROOT --runs $VARIANTS --compare filtered

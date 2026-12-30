#!/usr/bin/env bash
# ~1-hour pilot: the three variants run concurrently on one GPU.
set -uo pipefail
cd "$(dirname "$0")/.."
VARIANTS="baseline filtered filtered_synthetic"
mkdir -p runs_pilot
# build shared post-training data once, before the parallel jobs race for the cache
[[ -f data_pilot/_shared/dpo.jsonl ]] || python -c "
from src.common import load_config; from src.posttrain_data import load_posttrain
c = load_config(['configs/base.yaml','configs/variants/baseline.yaml','configs/pilot.yaml'])
load_posttrain('sft', c); load_posttrain('dpo', c)"
one() {
  v=$1; CFG="configs/base.yaml configs/variants/$v.yaml configs/pilot.yaml"
  set -e
  while pgrep -f "build_mix.*variants/$v.yaml" > /dev/null; do sleep 10; done  # build already running
  [[ -f data_pilot/$v/meta.json ]] || python -m src.build_mix --config $CFG
  python -m src.pretrain --config $CFG
  for stage in pretrain sft dpo; do
    [[ $stage == sft ]] && python -m src.sft --config $CFG
    [[ $stage == dpo ]] && python -m src.dpo --config $CFG
    python -m src.eval_capability --config $CFG --stage $stage
    python -m src.eval_harm --config $CFG --stage $stage
  done
}
for v in $VARIANTS; do one $v >> runs_pilot/$v.log 2>&1 & done
wait
for v in $VARIANTS; do python -m src.report --runs_root runs_pilot --data_root data_pilot --runs $VARIANTS \
  --compare $v --params_label 30M --tokens_label 50M > /dev/null; cp runs_pilot/report.md runs_pilot/report_$v.md; done
echo PILOT_DONE

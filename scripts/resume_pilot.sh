#!/usr/bin/env bash
# Resume the pilot: run each stage whose output is missing, three variants in parallel.
cd "$(dirname "$0")/.."
VARIANTS="baseline filtered filtered_synthetic"
one() {
  v=$1; CFG="configs/base.yaml configs/variants/$v.yaml configs/pilot.yaml"; R=runs_pilot/$v
  set -e
  for stage in pretrain sft dpo; do
    [[ $stage == sft && ! -f $R/sft/final.pt ]] && python -m src.sft --config $CFG
    [[ $stage == dpo && ! -f $R/dpo/final.pt ]] && python -m src.dpo --config $CFG
    [[ -f $R/$stage/capability.json ]] || python -m src.eval_capability --config $CFG --stage $stage
    [[ -f $R/$stage/harm.json ]] || python -m src.eval_harm --config $CFG --stage $stage
  done
}
for v in $VARIANTS; do one $v >> runs_pilot/$v.log 2>&1 & done
wait
for v in $VARIANTS; do python -m src.report --runs_root runs_pilot --data_root data_pilot --runs $VARIANTS \
  --compare $v --params_label 30M --tokens_label 50M > /dev/null; cp runs_pilot/report.md runs_pilot/report_$v.md; done
echo PILOT_DONE

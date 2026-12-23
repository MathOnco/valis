#!/usr/bin/env bash
# Run bench_register.py on the clean + synthetic control-tissue variants and evaluate
# each against a clean reference run.
#   benchmarks/run_control_suite.sh <tag> '<valis kwargs json>' [variants...]
# Clean reference: ~/valis-perf/results/control-clean-ref (created if missing).
set -u
TAG=$1; KW=${2:-'{}'}; shift 2 || true
PY=~/miniconda3/envs/slidescore/bin/python
DATA=~/valis-perf/data/control
RES=~/valis-perf/results
VARIANTS=${@:-clean he15_R he40_L he80_R dab40_B two_he80L_dab40R ctrl4_40R ctrl4_80L}
export PYTHONPATH=.
REF=$RES/control-clean-ref
if [ ! -f $REF/bench_result.json ]; then
  flock ~/valis-perf/bench.lock $PY benchmarks/bench_register.py --src $DATA/clean --out $REF --label clean-ref > $REF.log 2>&1
fi
for v in $VARIANTS; do
  OUT=$RES/control-$TAG-$v
  flock ~/valis-perf/bench.lock $PY benchmarks/bench_register.py --src $DATA/$v --out $OUT --label $TAG-$v --valis-kwargs "$KW" > $OUT.log 2>&1
  META=$DATA/${v}_meta.json; [ -f $META ] || META=""
  $PY benchmarks/eval_control_tissue.py --clean $REF --run $OUT ${META:+--meta $META} --clean-src $DATA/clean >> $OUT.log 2>&1
  echo "$v $(tail -1 $OUT.log)"
  $PY -c "import json;d=json.load(open('$OUT/bench_result.json'));m=d['metrics'];print('   total_s',d['total_s'],'rigid_D',round(m['rigid_D'],1),'non_rigid_D',round(m['non_rigid_D'],1))"
done

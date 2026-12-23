#!/usr/bin/env bash
# Base vs drop_unmatched_tissue on SlideScore study-5 (ACROBAT) cases, via the shared bench script.
#   benchmarks/run_control_slidescore.sh <tag> '<valis kwargs json>' case [case ...]
# Case ids are looked up in ~/valis-perf/registration_bench_ids.json. Runs hold the bench lock.
set -u
TAG=$1; KW=$2; shift 2
PY=~/miniconda3/envs/slidescore/bin/python
RES=~/valis-perf/results
export PYTHONPATH=.
for c in "$@"; do
  IDS=$($PY -c "import json;d=json.load(open('$HOME/valis-perf/registration_bench_ids.json'))['cases']['$c'];print(','.join(str(d[s]) for s in ['HE','ER','PGR','HER2','KI67'] if s in d))")
  OUT=$RES/control-ss-$TAG-c$c
  flock ~/valis-perf/bench.lock $PY ~/valis-perf/bench_register.py --slidescore-study 5 --slidescore-images $IDS \
      --out $OUT --label ss-$TAG-c$c --valis-kwargs "$KW" > $OUT.log 2>&1
  $PY -c "import json;d=json.load(open('$OUT/bench_result.json'));m=d['metrics'];print('$c', '$TAG', 'total_s',d['total_s'],'rigid_D',round(m.get('rigid_D',-1),1),'non_rigid_D',round(m.get('non_rigid_D',-1),1))" 2>/dev/null || echo "$c $TAG FAILED"
done

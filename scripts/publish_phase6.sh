#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
p=results/convergence/phase6
export PATH=/mnt/sda/ubuntu/anaconda3/envs/lkx_torch2.1/bin:$PATH
export NUMPY_MADVISE_HUGEPAGE=0
exec 8>"$p/logs/resume/publish.lock"
flock -n 8 || exit 3
if [[ ${1-} == --wait ]]; then
  until [[ $(find "$p/baselines" -name '*.json' | wc -l) -ge 23 && $(find "$p/test_runs" -name '*_test.json' | wc -l) -ge 51 && $(find "$p/p3_seed" -name '*_s1*.json' | wc -l) -ge 21 ]]; do sleep 45; done
fi
date
sha256sum --check "$p/mosei_freeze.sha256"
python scripts/summarize_phase6.py
python scripts/report_phase6.py
python scripts/package_phase6.py
date

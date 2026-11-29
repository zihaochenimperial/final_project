#!/bin/bash
# IDEA-005 direction pilot (frozen). Resumable: re-run this script at any time; finished runs are skipped
# and an interrupted run continues from its last complete epoch.
set -uo pipefail
cd "$(dirname "$0")/../.."
: "${WARDEN_DATA_ROOT:?export WARDEN_DATA_ROOT=\$HOME/data/rival10/RIVAL10}"
OUT=results/vibe/IDEA-005/runs; mkdir -p "$OUT" results/vibe/IDEA-005/logs
bash scripts/tb.sh >/dev/null || true
for seed in 0 1; do for arm in a b warden; do
  id=PILOT5_${arm}_r18_s${seed}
  if [ -f "$OUT/$id.json" ]; then echo "[queue] $id done"; continue; fi
  echo "[queue] start $id $(date +%T)"
  PYTHONUNBUFFERED=1 timeout 45m .venv/bin/python scripts/train.py arm=$arm model=r18 seed=$seed \
    +run_id=$id results_dir=$OUT wandb.mode=disabled data.edge_dir=cache/pidinet/table5_80860ac267 \
    >> results/vibe/IDEA-005/logs/$id.log 2>&1
  rc=$?
  if [ $rc -ne 0 ]; then echo "[queue] ABORT $id rc=$rc (124 = over 45 min)"; exit 1; fi
  if grep -qiE '"(loss|ce|region|presence|boundary|snr|cfar)": (NaN|-?Infinity|nan|-?inf)' results/vibe/IDEA-005/logs/$id.log; then
    echo "[queue] ABORT $id NaN/inf in training loss"; exit 1; fi
  echo "[queue] done $id $(date +%T)"
done; done
.venv/bin/python ideas/IDEA-005/analyze.py && echo "[queue] ALL DONE"

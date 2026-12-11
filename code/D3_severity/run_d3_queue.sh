#!/usr/bin/env bash
# Paper A D3: run all 15 cells for one severity on one GPU.
# Usage: run_d3_queue.sh GPU_INDEX SEVERITY   (severity 1 or 3)
set -uo pipefail
GPU="$1"; SEV="$2"
case "$SEV" in 1|3) ;; *) echo "Queue severity must be 1 or 3"; exit 2;; esac
HERE="$(cd "$(dirname "$0")" && pwd)"
CELLS=("D3FER_AffectNet rafdb" "D3FER_AffectNet fer2013" "D3FER_AffectNet expw"
 "FERMam_AffectNet rafdb" "FERMam_AffectNet fer2013" "FERMam_AffectNet expw"
 "FERMam_RAF affectnet7" "FERMam_RAF fer2013" "FERMam_RAF expw"
 "POSTERPP_AffectNet rafdb" "POSTERPP_AffectNet fer2013" "POSTERPP_AffectNet expw"
 "POSTERPP_RAF affectnet7" "POSTERPP_RAF fer2013" "POSTERPP_RAF expw")
export CUDA_VISIBLE_DEVICES="$GPU"
FAIL=0
for C in "${CELLS[@]}"; do
  read -r CFG TGT <<< "$C"
  ok=0
  for attempt in 1 2 3; do      # bounded retry (V4 lesson: CUDA init failures)
    if "$HERE/run_d3_cell.sh" "$SEV" "$CFG" "$TGT"; then ok=1; break; fi
    echo "RETRY $attempt failed: sev=$SEV $CFG $TGT"; sleep 30
  done
  [ "$ok" -eq 1 ] || { echo "CELL_FAILED sev=$SEV $CFG $TGT"; FAIL=1; }
done
[ "$FAIL" -eq 0 ] && echo "D3_QUEUE_COMPLETE gpu=$GPU sev=$SEV" || echo "D3_QUEUE_INCOMPLETE gpu=$GPU sev=$SEV"

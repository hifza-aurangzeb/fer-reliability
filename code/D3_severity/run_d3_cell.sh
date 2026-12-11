#!/usr/bin/env bash
# Paper A D3: one configuration-target cell at one severity, on the frozen
# seed-42 reference checkpoint. Adapted from scripts/run_stage2_target_cell.sh:
# same manifest resolution, environment choice, extractor arguments and
# completion checks; only the extractor folder, output root and severity differ.
# Usage: run_d3_cell.sh SEVERITY CONFIG_NAME EVAL_DOMAIN [MAX_DRAW]
#   MAX_DRAW (optional, default 15) limits stochastic draws; used only by the s2 gate.
set -euo pipefail
[ "$#" -ge 3 ] || { echo "Usage: $0 SEVERITY CONFIG EVAL_DOMAIN [MAX_DRAW]"; exit 2; }
SEV="$1"; CONFIG_NAME="$2"; EVAL_DOMAIN="$3"; MAX_DRAW="${4:-15}"
case "$SEV" in 1|2|3) ;; *) echo "Bad severity"; exit 2;; esac
ROOT=${HOME}/FER_2026_ANALYSIS/day6_pairwise_risk_transfer
D3=${HOME}/FER_2026_ANALYSIS/PAPER_A_DERIVED_WORKSPACE/D3_SEVERITY_V1
MANIFEST="$ROOT/stage1_config_manifest.json"
EXTRACTOR_ROOT="$D3/code"
if [ "$SEV" == 2 ]; then OUTPUT_ROOT="$D3/bank/sev2_gate"; else OUTPUT_ROOT="$D3/bank/sev${SEV}"; fi
LOG_ROOT="$D3/logs/sev${SEV}"
mkdir -p "$OUTPUT_ROOT" "$LOG_ROOT"
source ~/miniconda3/etc/profile.d/conda.sh
mapfile -t FIELDS < <(python - "$MANIFEST" "$CONFIG_NAME" "$EVAL_DOMAIN" <<'PY'
import json, sys
allowed={"D3FER_AffectNet":{"rafdb","fer2013","expw"},"FERMam_AffectNet":{"rafdb","fer2013","expw"},
 "FERMam_RAF":{"affectnet7","fer2013","expw"},"POSTERPP_AffectNet":{"rafdb","fer2013","expw"},
 "POSTERPP_RAF":{"affectnet7","fer2013","expw"}}
m,c,t=sys.argv[1:4]
if c not in allowed or t not in allowed[c]: raise SystemExit(f"Invalid cell {c} {t}")
cfg=json.load(open(m))["configurations"][c]
if not cfg["primary"]: raise SystemExit("Not primary")
for k in ["model_dir","train_domain","extractor","checkpoint","provenance"]: print(cfg[k])
print("|".join(cfg["env_candidates"]))
PY
)
MODEL_DIR="${FIELDS[0]}"; TRAIN_DOMAIN="${FIELDS[1]}"; EXTRACTOR="${FIELDS[2]}"
CHECKPOINT="${FIELDS[3]}"; PROVENANCE="${FIELDS[4]}"; ENV_CANDIDATES="${FIELDS[5]}"
SELECTED_ENV=""
IFS='|' read -ra CANDIDATES <<< "$ENV_CANDIDATES"
for E in "${CANDIDATES[@]}"; do
  if conda env list | awk '{print $1}' | grep -Fxq "$E"; then SELECTED_ENV="$E"; break; fi
done
[ -n "$SELECTED_ENV" ] || { echo "No env"; exit 4; }
conda activate "$SELECTED_ENV"
EXTRACTOR_PATH="$EXTRACTOR_ROOT/$EXTRACTOR"
[ -f "$EXTRACTOR_PATH" ] || { echo "Missing extractor $EXTRACTOR_PATH"; exit 5; }
[ -f "$CHECKPOINT" ] || { echo "Missing checkpoint"; exit 6; }
export FER_STAGE2_EVAL_DOMAIN="$EVAL_DOMAIN"
export FER_D3_SEVERITY="$SEV"
if [ "$MODEL_DIR" == "D3FER" ]; then export PYTHONPATH="$EXTRACTOR_ROOT/_shims${PYTHONPATH:+:$PYTHONPATH}"; echo "D3FER: transformers import shim active"; fi
echo "D3 CELL sev=$SEV $CONFIG_NAME -> $EVAL_DOMAIN env=$SELECTED_ENV GPU=${CUDA_VISIBLE_DEVICES:-UNSET} ckpt=$CHECKPOINT"
complete() { [[ -f "$1/logits.npy" && -f "$1/sample_metrics.csv" && -f "$1/run_metadata.json" ]]; }
repair() { if [ -d "$1" ] && ! complete "$1"; then echo "Removing incomplete $1"; rm -rf "$1"; fi; }
tidy() { if complete "$1"; then rm -f "$1/embeddings.npy"; else echo "ERROR incomplete $1"; exit 7; fi; }
DET_ROOT="$OUTPUT_ROOT/deterministic"
DET_BASE="$DET_ROOT/$MODEL_DIR/train_${TRAIN_DOMAIN}/eval_${EVAL_DOMAIN}"
DET=("gaussian_blur_s${SEV}" "brightness_s${SEV}" "jpeg_s${SEV}")
MISS=0; for F in "${DET[@]}"; do repair "$DET_BASE/$F"; complete "$DET_BASE/$F" || MISS=1; done
if [ "$MISS" -eq 1 ]; then
  unset FER_STAGE1_DRAW_INDEX 2>/dev/null || true
  export FER_STAGE2_FAMILY_MODE=deterministic
  python -B "$EXTRACTOR_PATH" --checkpoint "$CHECKPOINT" --train-domain "$TRAIN_DOMAIN" \
    --eval-domain "$EVAL_DOMAIN" --output-root "$DET_ROOT" \
    --provenance "${PROVENANCE}_D3_sev${SEV}_${EVAL_DOMAIN}_deterministic" 2>&1 \
    | tee "$LOG_ROOT/${CONFIG_NAME}_${EVAL_DOMAIN}_deterministic.log"
fi
for F in "${DET[@]}"; do tidy "$DET_BASE/$F"; done
STO=("gaussian_noise_s${SEV}" "random_occlusion_s${SEV}")
for DRAW in $(seq 0 "$MAX_DRAW"); do
  D2=$(printf "%02d" "$DRAW"); DR="$OUTPUT_ROOT/draw_${D2}"
  BASE="$DR/$MODEL_DIR/train_${TRAIN_DOMAIN}/eval_${EVAL_DOMAIN}"
  MISS=0; for F in "${STO[@]}"; do repair "$BASE/$F"; complete "$BASE/$F" || MISS=1; done
  if [ "$MISS" -eq 1 ]; then
    export FER_STAGE2_FAMILY_MODE=stochastic FER_STAGE1_DRAW_INDEX="$DRAW"
    python -B "$EXTRACTOR_PATH" --checkpoint "$CHECKPOINT" --train-domain "$TRAIN_DOMAIN" \
      --eval-domain "$EVAL_DOMAIN" --output-root "$DR" \
      --provenance "${PROVENANCE}_D3_sev${SEV}_${EVAL_DOMAIN}_draw_${D2}" 2>&1 \
      | tee "$LOG_ROOT/${CONFIG_NAME}_${EVAL_DOMAIN}_draw_${D2}.log"
  fi
  for F in "${STO[@]}"; do tidy "$BASE/$F"; done
done
unset FER_STAGE1_DRAW_INDEX FER_STAGE2_FAMILY_MODE FER_STAGE2_EVAL_DOMAIN FER_D3_SEVERITY 2>/dev/null || true
echo "D3_CELL_COMPLETE sev=$SEV $CONFIG_NAME -> $EVAL_DOMAIN"

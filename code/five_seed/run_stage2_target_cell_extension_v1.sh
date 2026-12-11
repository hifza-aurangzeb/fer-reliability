#!/usr/bin/env bash

set -euo pipefail


if [ "$#" -ne 2 ]; then
    echo "Usage:"
    echo "$0 CONFIG_NAME EVAL_DOMAIN"
    exit 2
fi


CONFIG_NAME="$1"
EVAL_DOMAIN="$2"


ROOT="${HOME}/FER_2026_ANALYSIS/day6_pairwise_risk_transfer"

MANIFEST="${QCV_EXT_MANIFEST:?Missing manifest}"

EXTRACTOR_ROOT="$ROOT/scripts/stage2_target_extractors"

OUTPUT_ROOT="${QCV_EXT_OUTPUT_ROOT:?Missing output root}"

LOG_ROOT="${QCV_EXT_LOG_ROOT:?Missing log root}"


mkdir -p \
    "$OUTPUT_ROOT" \
    "$LOG_ROOT"


source ~/miniconda3/etc/profile.d/conda.sh


# =============================================================================
# Resolve frozen configuration and validate genuine unseen target.
# =============================================================================

mapfile -t FIELDS < <(
python - "$MANIFEST" "$CONFIG_NAME" "$EVAL_DOMAIN" <<'PY'
import json
import sys


manifest_path = sys.argv[1]
config_name = sys.argv[2]
target = sys.argv[3]


allowed = {
    "D3FER_AffectNet": {
        "rafdb",
        "fer2013",
        "expw",
    },

    "FERMam_AffectNet": {
        "rafdb",
        "fer2013",
        "expw",
    },

    "FERMam_RAF": {
        "affectnet7",
        "fer2013",
        "expw",
    },

    "POSTERPP_AffectNet": {
        "rafdb",
        "fer2013",
        "expw",
    },

    "POSTERPP_RAF": {
        "affectnet7",
        "fer2013",
        "expw",
    },
}


if config_name not in allowed:
    raise SystemExit(
        "Configuration is not one of "
        "the five primary Stage-2 configurations: "
        f"{config_name}"
    )


if target not in allowed[
    config_name
]:
    raise SystemExit(
        f"Invalid unseen target "
        f"{target} for {config_name}"
    )


with open(
    manifest_path,
    "r",
    encoding="utf-8",
) as handle:
    data = json.load(
        handle
    )


cfg = data[
    "configurations"
][
    config_name
]


if not cfg[
    "primary"
]:
    raise SystemExit(
        "Sensitivity-only configuration "
        "cannot enter primary Stage 2."
    )


print(
    cfg["model_dir"]
)

print(
    cfg["train_domain"]
)

print(
    cfg["extractor"]
)

print(
    cfg["checkpoint"]
)

print(
    cfg["provenance"]
)

print(
    "|".join(
        cfg[
            "env_candidates"
        ]
    )
)
PY
)


MODEL_DIR="${FIELDS[0]}"
TRAIN_DOMAIN="${FIELDS[1]}"
EXTRACTOR="${FIELDS[2]}"
CHECKPOINT="${FIELDS[3]}"
PROVENANCE="${FIELDS[4]}"
ENV_CANDIDATES="${FIELDS[5]}"


case "$EVAL_DOMAIN" in

    affectnet7)
        EXPECTED_N=3493
        ;;

    rafdb)
        EXPECTED_N=3068
        ;;

    fer2013)
        EXPECTED_N=3589
        ;;

    expw)
        EXPECTED_N=9091
        ;;

    *)
        echo "Unknown target: $EVAL_DOMAIN"
        exit 3
        ;;
esac


# =============================================================================
# Resolve environment.
# =============================================================================

SELECTED_ENV=""


IFS='|' read -ra CANDIDATES \
    <<< "$ENV_CANDIDATES"


for ENV_NAME in "${CANDIDATES[@]}"
do

    if conda env list \
        | awk '{print $1}' \
        | grep -Fxq "$ENV_NAME"
    then
        SELECTED_ENV="$ENV_NAME"
        break
    fi

done


if [ -z "$SELECTED_ENV" ]; then

    echo "ERROR: no usable conda environment."
    echo "Candidates: $ENV_CANDIDATES"

    exit 4
fi


conda activate \
    "$SELECTED_ENV"


EXTRACTOR_PATH="$EXTRACTOR_ROOT/$EXTRACTOR"

EXTRACTOR_PY=(python -B)

if [[ "$MODEL_DIR" == "D3FER" ]]; then
    EXTRACTOR_PY+=("${QCV_EXT_COMPAT:?Missing compatibility wrapper}")
fi



if [ ! -f "$EXTRACTOR_PATH" ]; then
    echo "Missing extractor:"
    echo "$EXTRACTOR_PATH"
    exit 5
fi


if [ ! -f "$CHECKPOINT" ]; then
    echo "Missing checkpoint:"
    echo "$CHECKPOINT"
    exit 6
fi


export FER_STAGE2_EVAL_DOMAIN="$EVAL_DOMAIN"


echo
echo "======================================================================"
echo "STAGE-2 TARGET qCV CELL"
echo "======================================================================"
echo "config      : $CONFIG_NAME"
echo "model       : $MODEL_DIR"
echo "source      : $TRAIN_DOMAIN"
echo "target      : $EVAL_DOMAIN"
echo "target N    : $EXPECTED_N"
echo "environment : $SELECTED_ENV"
echo "checkpoint  : $CHECKPOINT"
echo "GPU visible : ${CUDA_VISIBLE_DEVICES:-UNSET}"
echo "======================================================================"
echo


# =============================================================================
# Helpers
# =============================================================================

condition_complete() {

    local directory="$1"

    [[ \
        -f "$directory/logits.npy" \
        && \
        -f "$directory/sample_metrics.csv" \
        && \
        -f "$directory/run_metadata.json" \
    ]]
}


repair_partial() {

    local directory="$1"

    if [ -d "$directory" ]; then

        if condition_complete \
            "$directory"
        then
            return
        fi

        echo "Removing incomplete condition:"
        echo "$directory"

        rm -rf \
            "$directory"
    fi
}


cleanup_embedding() {

    local directory="$1"

    if condition_complete \
        "$directory"
    then
        rm -f \
            "$directory/embeddings.npy"
    fi
}


verify_family() {

    local directory="$1"

    if ! condition_complete \
        "$directory"
    then
        echo "ERROR: incomplete condition:"
        echo "$directory"
        exit 7
    fi
}


# =============================================================================
# PART A — THREE DETERMINISTIC FAMILIES
# =============================================================================

DET_ROOT="$OUTPUT_ROOT/deterministic"

DET_BASE="$DET_ROOT/$MODEL_DIR/train_${TRAIN_DOMAIN}/eval_${EVAL_DOMAIN}"


DET_FAMILIES=(
    "gaussian_blur_s2"
    "brightness_s2"
    "jpeg_s2"
)


DET_MISSING=0


for FAMILY in "${DET_FAMILIES[@]}"
do

    DIRECTORY="$DET_BASE/$FAMILY"

    repair_partial \
        "$DIRECTORY"

    if ! condition_complete \
        "$DIRECTORY"
    then
        DET_MISSING=1
    fi

done


if [ "$DET_MISSING" -eq 0 ]; then

    echo \
        "$CONFIG_NAME -> $EVAL_DOMAIN deterministic already complete; skipping."

else

    unset FER_STAGE1_DRAW_INDEX \
        2>/dev/null \
        || true

    export FER_STAGE2_FAMILY_MODE="deterministic"


    DET_LOG="$LOG_ROOT/${CONFIG_NAME}_${EVAL_DOMAIN}_deterministic.log"


    echo
    echo "----------------------------------------------------------------------"
    echo "DETERMINISTIC START: $(date --iso-8601=seconds)"
    echo "----------------------------------------------------------------------"


    "${EXTRACTOR_PY[@]}" \
        "$EXTRACTOR_PATH" \
        --checkpoint "$CHECKPOINT" \
        --train-domain "$TRAIN_DOMAIN" \
        --eval-domain "$EVAL_DOMAIN" \
        --output-root "$DET_ROOT" \
        --provenance \
            "${PROVENANCE}_stage2_target_${EVAL_DOMAIN}_deterministic" \
        2>&1 \
        | tee "$DET_LOG"

fi


for FAMILY in "${DET_FAMILIES[@]}"
do

    DIRECTORY="$DET_BASE/$FAMILY"

    verify_family \
        "$DIRECTORY"

    cleanup_embedding \
        "$DIRECTORY"

done


# =============================================================================
# PART B — 16 STOCHASTIC DRAWS × TWO FAMILIES
# =============================================================================

STOCH_FAMILIES=(
    "gaussian_noise_s2"
    "random_occlusion_s2"
)


for DRAW in $(seq 0 15)
do

    DRAW2=$(printf "%02d" "$DRAW")

    DRAW_ROOT="$OUTPUT_ROOT/draw_${DRAW2}"

    DRAW_BASE="$DRAW_ROOT/$MODEL_DIR/train_${TRAIN_DOMAIN}/eval_${EVAL_DOMAIN}"


    DRAW_MISSING=0


    for FAMILY in "${STOCH_FAMILIES[@]}"
    do

        DIRECTORY="$DRAW_BASE/$FAMILY"

        repair_partial \
            "$DIRECTORY"

        if ! condition_complete \
            "$DIRECTORY"
        then
            DRAW_MISSING=1
        fi

    done


    if [ "$DRAW_MISSING" -eq 0 ]; then

        echo \
            "$CONFIG_NAME -> $EVAL_DOMAIN draw=$DRAW2 already complete; skipping."

    else

        export FER_STAGE2_FAMILY_MODE="stochastic"

        export FER_STAGE1_DRAW_INDEX="$DRAW"


        DRAW_LOG="$LOG_ROOT/${CONFIG_NAME}_${EVAL_DOMAIN}_draw_${DRAW2}.log"


        echo
        echo "----------------------------------------------------------------------"
        echo \
            "$CONFIG_NAME -> $EVAL_DOMAIN | draw=$DRAW2 | start=$(date --iso-8601=seconds)"
        echo "----------------------------------------------------------------------"


        "${EXTRACTOR_PY[@]}" \
            "$EXTRACTOR_PATH" \
            --checkpoint "$CHECKPOINT" \
            --train-domain "$TRAIN_DOMAIN" \
            --eval-domain "$EVAL_DOMAIN" \
            --output-root "$DRAW_ROOT" \
            --provenance \
                "${PROVENANCE}_stage2_target_${EVAL_DOMAIN}_draw_${DRAW2}" \
            2>&1 \
            | tee "$DRAW_LOG"

    fi


    for FAMILY in "${STOCH_FAMILIES[@]}"
    do

        DIRECTORY="$DRAW_BASE/$FAMILY"

        verify_family \
            "$DIRECTORY"

        cleanup_embedding \
            "$DIRECTORY"

    done

done


unset FER_STAGE1_DRAW_INDEX \
    2>/dev/null \
    || true

unset FER_STAGE2_FAMILY_MODE \
    2>/dev/null \
    || true

unset FER_STAGE2_EVAL_DOMAIN \
    2>/dev/null \
    || true


echo
echo "======================================================================"
echo "STAGE-2 TARGET CELL COMPLETE"
echo "$CONFIG_NAME -> $EVAL_DOMAIN"
echo "======================================================================"
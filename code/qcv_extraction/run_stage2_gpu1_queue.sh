#!/usr/bin/env bash

set -euo pipefail


cd ${HOME}/FER_2026_ANALYSIS/day6_pairwise_risk_transfer

export CUDA_VISIBLE_DEVICES=1


echo "============================================================"
echo "STAGE-2 GPU1 QUEUE START"
date
echo "============================================================"


# ---------------------------------------------------------------------
# FERMam / AffectNet
# ---------------------------------------------------------------------

./scripts/run_stage2_target_cell.sh \
    FERMam_AffectNet \
    rafdb

./scripts/run_stage2_target_cell.sh \
    FERMam_AffectNet \
    fer2013

./scripts/run_stage2_target_cell.sh \
    FERMam_AffectNet \
    expw


# ---------------------------------------------------------------------
# FERMam / RAF — large target
# ---------------------------------------------------------------------

./scripts/run_stage2_target_cell.sh \
    FERMam_RAF \
    expw


# ---------------------------------------------------------------------
# POSTER++ / RAF
# ---------------------------------------------------------------------

./scripts/run_stage2_target_cell.sh \
    POSTERPP_RAF \
    affectnet7

./scripts/run_stage2_target_cell.sh \
    POSTERPP_RAF \
    fer2013

./scripts/run_stage2_target_cell.sh \
    POSTERPP_RAF \
    expw


echo "============================================================"
echo "STAGE-2 GPU1 QUEUE COMPLETE"
date
echo "============================================================"
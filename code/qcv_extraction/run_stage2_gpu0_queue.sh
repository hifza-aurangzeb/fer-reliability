#!/usr/bin/env bash

set -euo pipefail


cd ${HOME}/FER_2026_ANALYSIS/day6_pairwise_risk_transfer

export CUDA_VISIBLE_DEVICES=0


echo "============================================================"
echo "STAGE-2 GPU0 QUEUE START"
date
echo "============================================================"


# ---------------------------------------------------------------------
# POSTER++ / AffectNet
# ---------------------------------------------------------------------

./scripts/run_stage2_target_cell.sh \
    POSTERPP_AffectNet \
    rafdb

./scripts/run_stage2_target_cell.sh \
    POSTERPP_AffectNet \
    fer2013

./scripts/run_stage2_target_cell.sh \
    POSTERPP_AffectNet \
    expw


# ---------------------------------------------------------------------
# D3FER / AffectNet
# ---------------------------------------------------------------------

./scripts/run_stage2_target_cell.sh \
    D3FER_AffectNet \
    rafdb

./scripts/run_stage2_target_cell.sh \
    D3FER_AffectNet \
    fer2013

./scripts/run_stage2_target_cell.sh \
    D3FER_AffectNet \
    expw


# ---------------------------------------------------------------------
# FERMam / RAF — two smaller targets
# ---------------------------------------------------------------------

./scripts/run_stage2_target_cell.sh \
    FERMam_RAF \
    affectnet7

./scripts/run_stage2_target_cell.sh \
    FERMam_RAF \
    fer2013


echo "============================================================"
echo "STAGE-2 GPU0 QUEUE COMPLETE"
date
echo "============================================================"
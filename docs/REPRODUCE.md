# Reproduction guide

Paths in the code refer to the original workstation layout (`${HOME}/FER_2026_ANALYSIS/...`).
Edit the path constants at the top of each script to match your layout.

## Order of execution

| Step | Script | Produces | Gate / marker |
|---|---|---|---|
| 1 | `code/qcv_extraction/run_stage2_target_cell.sh CONFIG TARGET` | 35 perturbed views per image (logits) | `STAGE-2 TARGET CELL COMPLETE` |
| 2 | `code/qcv_assembly/stage2_assemble_target_qcv.py` | qCV matrices (label-free) | qCV within [0,1]; no clean ties |
| 3 | `code/repeatability/*` | split-half and non-ceiling repeatability | r ≥ 0.50, lower bound > 0.30 |
| 4 | `code/predictive_R02_R03/*` | R02 primary and R03 SHA256-corrected effects | 0 cross-fold SHA groups |
| 5 | `code/five_seed/*` | five-seed qCV and cross-seed statistics | `ALL150_CROSS_SEED_COMPARISONS_VERIFIED` |
| 6 | `code/offline_V3/*` | ensemble, ablation, calibration and selective metrics | `ALL15_BASELINES_RECONSTRUCTED`, `FINAL_OFFLINE_COMPARISONS_COMPLETE` |
| 7 | `code/D1_five_seed_pair_error/... --gates-only`, then full run | five-seed replication | `ALL15_SEED42_GATES_PASS`, `D1_FIVE_SEED_COMPLETE` |
| 8 | `code/D3_severity/d3_setup.sh`, gate, queues, analysis | severity sensitivity | `D3_SEV2_GATE_PASS`, `D3_GATE_A_PASS`, `D3_SEVERITY_COMPLETE` |

## Pre-registered decision rules

- **D1:** a new seed passes if ≥4/5 configurations are negative and the equal-configuration
  95% bootstrap interval is below zero; D1 replicates if ≥3 of 4 new seeds pass.
- **D3:** a severity passes under the same rule; D3 is robust if severities 1 and 3 both pass.

Both rules were fixed before any new-seed or new-severity output existed (see `results/*/PROTOCOL_*.json`).

## Definitions needed to reuse the analyses

- Baseline predictors: |clean logit pair margin|, max softmax probability, entropy (nats),
  top-1 minus top-2 softmax probability, pair identity (21 levels).
- LOW25: the ⌊N/4⌋ records with the smallest |clean pair margin| in each configuration–target cell.
- Folds: five-fold stratified group cross-fitting within each configuration–target cell,
  grouped by SHA-256 image content (R03), built from the target test split only.
- Pooling: equal-target configuration means; REML with Hartung–Knapp intervals across the
  five configurations.

## Environment notes

Python 3.9; PyTorch 2.1.1 + CUDA 11.8 (model-specific environments per architecture);
NumPy, pandas, SciPy, scikit-learn for the statistics. Provenance note: the D3FER environment
later received an incompatible `transformers` upgrade; `code/D3_severity/_shims/` neutralizes
it without changing outputs (verified bit-identical).

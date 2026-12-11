# Reliability Beyond Prediction — code and derived results

Reproducibility repository for *Reliability Beyond Prediction: From Diagnostic Evidence to
Actionability in Facial Expression Recognition under Distribution Shift* (submitted to IEEE
Transactions on Affective Computing).

The paper asks how far evidence from a local reliability signal for facial expression
recognition (FER) can be trusted under cross-dataset shift. It separates five evidence
questions — repeatability, incremental prediction, multiclass composition, training
actionability and manipulation fidelity — and tests them for **qCV**, an image–class-pair
measure of how consistently a model's ordering of two expression classes persists under
controlled image perturbations.

## What is in this repository

| Folder | Contents |
|---|---|
| `code/qcv_extraction/` | Perturbation bank (`corruption_ops_locked.py`), extractors for POSTER++, FERMam and D3FER, cell runner, configuration manifest |
| `code/qcv_assembly/` | Frozen qCV assembler (sign agreement of clean vs. perturbed pair margins; 35 views; equal family weights) |
| `code/repeatability/` | Split-half and non-ceiling repeatability analyses |
| `code/predictive_R02_R03/` | Pair-error cross-fitting, R02 primary analysis, R03 SHA256-grouped correction, global-invariance control |
| `code/five_seed/` | Five-seed qCV extraction and cross-seed reproducibility (150 checkpoint pairs) |
| `code/offline_V3/` | Deep-ensemble comparison, leave-one-family-out ablation, calibration and selective metrics |
| `code/D1_five_seed_pair_error/` | Five-seed replication of the incremental pair-error effect (pre-registered rule) |
| `code/D3_severity/` | Perturbation-severity sensitivity (locked severities 1 and 3; pre-registered rule) |
| `code/figures/` | Script that regenerates the robustness figure from `results/` |
| `results/` | Aggregated outputs (configuration- and cell-level; no per-image rows) with their SHA-256 manifests (`OUTPUT_SHA256SUMS.txt`) |
| `manuscript/numbers.tex` | Every number macro used in the paper |
| `docs/REPRODUCE.md` | Order of execution, gate markers and expected outputs |

## What is not included, and why

- **Datasets** (AffectNet, RAF-DB, FER2013, ExpW). Their licences do not permit
  redistribution. Obtain them from the original providers; `docs/REPRODUCE.md` lists the
  expected splits and record counts.
- **Logits, embeddings and per-image qCV matrices** (per-image data derived from licensed images).
- **Trained checkpoints** (41 files, 7.1 GB) will be deposited in a public archive with a DOI.
  Their SHA-256 hashes are already listed in `docs/CHECKPOINT_SHA256.csv`; all 41 match the
  hashes written in the original run records, so a deposited file can be checked against them.
- **Third-party model code** (POSTER++, FERMam, D3FER). Use the authors' original
  repositories; our extractors load their checkpoints without modification.

Because of these restrictions, this repository supports **re-running the statistical
analyses from the released aggregates and auditing every reported number**. Reproducing the
full pipeline from images requires the datasets and retrained checkpoints. We have verified
reproducibility internally — for example, the D3 severity-2 rerun reproduced the frozen logits
bit-for-bit, and the D1/V3 baseline refits matched saved predictions within 1e-4 nats —
but no independent external replication has been carried out yet.

## Quick start (statistics only)

```bash
pip install numpy pandas scipy scikit-learn matplotlib
python code/figures/make_fig_robustness.py        # regenerates Figure4_qCV_robustness.pdf
sha256sum -c RELEASE_SHA256SUMS.txt                 # verifies every file in the release
```

## Key results (all from `results/`)

- qCV adds held-out pair-error information beyond confidence, margin, pair identity,
  global invariance and a five-member deep ensemble (0.75–1.31% lower log loss).
- The effect replicates on all four additional training seeds and at milder and stronger
  perturbation severities (pre-registered rules), but it is modest, heterogeneous across
  configurations, and concentrated in ExpW.
- It does not support multiclass composition (0/15 target cells), a practical training
  benefit over the stronger matched baseline, or a causal interpretation (fidelity 0/5).

## Licence

Code: MIT (`LICENSE`). Derived results: CC BY 4.0 (`LICENSE-DATA.md`). Dataset and
third-party model licences continue to apply to anything derived from them.

"""Paper A D3 gate: the versioned D3 pipeline run at severity 2 must reproduce
the frozen primary bank (results/stage2_target_qcv) for the same checkpoint.

Compared conditions per gate cell: blur/brightness/jpeg (deterministic) and
noise/occlusion draw 00. PASS requires, for every condition, identical paths and
labels and >= 99.99% agreement of the pairwise-preservation indicator
(sign(clean margin) == sign(perturbed margin)) with the frozen bank.
Max |logit| differences are reported (GPU nondeterminism can give ~1e-5).
"""
from pathlib import Path
from itertools import combinations
import json, sys
import numpy as np, pandas as pd

FER = Path('${HOME}/FER_2026_ANALYSIS')
FROZEN = FER/'day6_pairwise_risk_transfer/results/stage2_target_qcv'
GATE = FER/'PAPER_A_DERIVED_WORKSPACE/D3_SEVERITY_V1/bank/sev2_gate'
CLEAN = FER/'day4_ccdea/embeddings'
PAIRS = np.array(list(combinations(range(7), 2)))
CELLS = [('D3FER', 'affectnet7', 'rafdb'), ('FERMam', 'affectnet7', 'rafdb'), ('POSTERv2', 'affectnet7', 'rafdb')]
CONDS = [('deterministic', f) for f in ['gaussian_blur_s2', 'brightness_s2', 'jpeg_s2']] + \
        [('draw_00', f) for f in ['gaussian_noise_s2', 'random_occlusion_s2']]

def preserve(clean, pert):
    a, b = PAIRS[:, 0], PAIRS[:, 1]
    return ((clean[:, a] - clean[:, b]) * (pert[:, a] - pert[:, b])) > 0

rows = []; ok_all = True
for model, src, tgt in CELLS:
    clean = np.load(CLEAN/model/f'train_{src}'/f'eval_{tgt}'/'logits.npy').astype(float)
    for sub, fam in CONDS:
        rel = Path(sub)/model/f'train_{src}'/f'eval_{tgt}'/fam
        fz, gt = FROZEN/rel, GATE/rel
        lf = np.load(fz/'logits.npy').astype(float); lg = np.load(gt/'logits.npy').astype(float)
        mf = pd.read_csv(fz/'sample_metrics.csv'); mg = pd.read_csv(gt/'sample_metrics.csv')
        same_rows = mf.path.astype(str).tolist() == mg.path.astype(str).tolist() and np.array_equal(mf.label, mg.label)
        agree = float((preserve(clean, lf) == preserve(clean, lg)).mean())
        md = json.loads((gt/'run_metadata.json').read_text())
        ok = same_rows and agree >= 0.9999 and lf.shape == lg.shape and md.get('d3_severity') == 2
        ok_all &= ok
        rows.append(dict(model=model, target=tgt, condition=fam, draw=sub, same_paths_labels=same_rows,
                         max_abs_logit_diff=float(np.abs(lf - lg).max()), exact_equal=bool(np.array_equal(lf, lg)),
                         preservation_agreement=agree, PASS=bool(ok)))
r = pd.DataFrame(rows); print(r.to_string(index=False))
out = GATE.parent.parent/'D3_SEV2_GATE_V1.csv'; r.to_csv(out, index=False)
print('D3_SEV2_GATE_PASS' if ok_all else 'D3_SEV2_GATE_FAIL'); sys.exit(0 if ok_all else 1)

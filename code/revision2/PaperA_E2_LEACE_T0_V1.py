"""Paper A - exploratory E2: manipulation fidelity (Question 5) with closed-form LEACE instead of 16-direction INLP.

Pre-registered 2026-12-16 (project doc 14) before any result. Exploratory; reported after the prespecified T0 analysis.
Everything except the eraser is the frozen T0 protocol, imported from the hash-pinned T0 script:
the same standardized embeddings (source bank; day4 target embeddings), the same StratifiedKFold folds
(N_FOLDS, FOLD_SEED), the same class-conditional design, the same fresh balanced LinearSVC probe fitted on
fit folds and scored on held-out folds (probe_bacc), the same probe seeds, and the same criterion
(mean within-class domain balanced-accuracy drop >= T0_DROP per configuration).
Eraser: class-conditional LEACE (Belrose et al., 2023) for the binary domain concept, fitted on the fit folds only:
  r(x) = x - W^+ P W (x - mu),  W = (Sigma_xx^{1/2})^+,  P = projection onto span(W Sigma_xz).
Gate (before any post-erasure value is used): the pre-erasure probe accuracies reproduce the frozen
T0_CLASS_DOMAIN_DECODABILITY.csv rows (same config, target, fold, class) to 1e-9.
Rule: per configuration, mean drop >= T0_DROP -> fidelity met with LEACE. Reported either way.
"""
from pathlib import Path
import importlib.util, hashlib, json, platform, sys, time
import numpy as np, pandas as pd, sklearn

DAY6 = Path('/home/hifza/FER_2026_ANALYSIS/day6_pairwise_risk_transfer')
T0_PATH = DAY6/'ccdea_causal_erasure/scripts/build_t0_oracle_erasure.py'
T0_SHA = '9633c474c5f3ad7f951824ed45c1f812aa3f0963f22b7baa879d2fef68c51681'
T0_RES = DAY6/'ccdea_causal_erasure/results'
OUT = Path('/home/hifza/FER_2026_ANALYSIS/PAPER_A_DERIVED_WORKSPACE/LEACE_T0_V1')

def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()

def require(x, m):
    if not x: raise RuntimeError(m)

def fit_leace(xs, xt, eps=1e-8):
    """Closed-form LEACE eraser for a binary concept (source=0, target=1). Returns (mu, A) with r(x) = x - (x-mu) @ A."""
    x = np.concatenate([xs, xt]).astype(np.float64); z = np.r_[np.zeros(len(xs)), np.ones(len(xt))]
    mu = x.mean(0); xc = x - mu; zc = z - z.mean()
    S = xc.T @ xc / len(x); sxz = xc.T @ zc / len(x)
    ev, V = np.linalg.eigh(S); keep = ev > eps * ev.max()
    W = (V[:, keep] / np.sqrt(ev[keep])) @ V[:, keep].T          # (Sigma^{1/2})^+  (symmetric)
    Wi = (V[:, keep] * np.sqrt(ev[keep])) @ V[:, keep].T         # W^+ = Sigma^{1/2} on its support
    u = W @ sxz; nu = np.linalg.norm(u)
    if nu == 0: return mu, np.zeros_like(S)
    u = u / nu; P = np.outer(u, u)
    A = (Wi @ P @ W).T                                            # row-vector form: (x-mu) @ A = (W^+ P W (x-mu))^T
    return mu, A

def erase(x, mu, A):
    x = x.astype(np.float64); return (x - (x - mu) @ A).astype(np.float32)

if __name__ == '__main__':
    require(not OUT.exists(), f'Refusing existing output {OUT}')
    require(sha(T0_PATH) == T0_SHA, 'T0 script hash mismatch')
    spec = importlib.util.spec_from_file_location('t0', T0_PATH); t0 = importlib.util.module_from_spec(spec); spec.loader.exec_module(t0)
    from sklearn.model_selection import StratifiedKFold
    frozen = pd.read_csv(T0_RES/'T0_CLASS_DOMAIN_DECODABILITY.csv')
    rows = []; t_start = time.time()
    for config, cs in t0.CONFIGS.items():
        xs, ys, mean, scale = t0.load_source(config)
        src_splits = list(StratifiedKFold(n_splits=t0.N_FOLDS, shuffle=True, random_state=t0.FOLD_SEED).split(np.zeros(len(ys)), ys))
        for target_key in cs['targets']:
            tname = t0.TARGET_NAMES[target_key]
            xt, yt = t0.load_target(cs, target_key, mean, scale)
            tgt_splits = list(StratifiedKFold(n_splits=t0.N_FOLDS, shuffle=True, random_state=t0.FOLD_SEED).split(np.zeros(len(yt)), yt))
            for fold in range(t0.N_FOLDS):
                src_fit, src_hold = src_splits[fold]; tgt_fit, tgt_hold = tgt_splits[fold]
                for cls in range(7):
                    sf = src_fit[ys[src_fit] == cls]; sh = src_hold[ys[src_hold] == cls]
                    tf = tgt_fit[yt[tgt_fit] == cls]; th = tgt_hold[yt[tgt_hold] == cls]
                    seed = t0.FOLD_SEED + 1000 * fold + 100 * cls
                    pre = t0.probe_bacc(xs[sf], xt[tf], xs[sh], xt[th], seed + 50000)
                    mu, A = fit_leace(xs[sf], xt[tf])
                    post = t0.probe_bacc(erase(xs[sf], mu, A), erase(xt[tf], mu, A), erase(xs[sh], mu, A), erase(xt[th], mu, A), seed + 60000)
                    # in-sample check: erased fit-fold domain means coincide (LEACE property)
                    gap = float(np.abs(erase(xs[sf], mu, A).astype(np.float64).mean(0) - erase(xt[tf], mu, A).astype(np.float64).mean(0)).max())
                    rows.append({'config': config, 'target': tname, 'fold': fold, 'class': cls, 'domain_bacc_pre': pre,
                                 'domain_bacc_post_leace': post, 'drop': pre - post, 'fit_mean_gap_after': gap})
            print(f'{config} {tname} done ({time.time()-t_start:.0f}s)', flush=True)
    r = pd.DataFrame(rows)
    m = r.merge(frozen[['config', 'target', 'fold', 'class', 'domain_bacc_pre']], on=['config', 'target', 'fold', 'class'], suffixes=('', '_frozen'), how='left')
    require(m.domain_bacc_pre_frozen.notna().all(), 'Gate: rows missing in frozen T0 file')
    gate = float((m.domain_bacc_pre - m.domain_bacc_pre_frozen).abs().max())
    print(f'GATE pre-erasure reproduction max |diff| = {gate:.2e}', flush=True)
    require(gate <= 1e-9, 'GATE FAILED: pre-erasure probe does not reproduce frozen T0')
    OUT.mkdir(parents=True)
    r.to_csv(OUT/'E2_CLASS_LEACE_V1.csv', index=False)
    frozen_cfg = pd.read_csv(T0_RES/'T0_CONFIG_SUMMARY.csv').set_index('config')
    cfg = r.groupby('config')[['domain_bacc_pre', 'domain_bacc_post_leace', 'drop']].mean()
    cfg['pre_matches_T0_summary'] = [abs(cfg.loc[c, 'domain_bacc_pre'] - frozen_cfg.loc[c, 'domain_bacc_pre']) < 1e-9 for c in cfg.index]
    cfg['inlp16_drop_T0'] = frozen_cfg.loc[cfg.index, 'domain_bacc_drop']
    cfg['LEACE_fidelity_met'] = cfg['drop'] >= t0.T0_DROP
    cfg.to_csv(OUT/'E2_CONFIG_LEACE_V1.csv')
    (OUT/'E2_PROTOCOL_V1.json').write_text(json.dumps({'rule': 'per-configuration mean within-class domain bAcc drop >= T0_DROP',
        'T0_DROP': t0.T0_DROP, 'eraser': 'class-conditional LEACE, binary domain concept, rank 1, fit folds only',
        'gate_pre_max_abs_diff': gate, 't0_sha256': T0_SHA, 'script_sha256': sha(Path(__file__)), 'python': platform.python_version(),
        'numpy': np.__version__, 'sklearn': sklearn.__version__, 'max_fit_mean_gap_after': float(r.fit_mean_gap_after.max())}, indent=2) + '\n')
    (OUT/'OUTPUT_SHA256SUMS.txt').write_text(''.join(f'{sha(p)}  {p.name}\n' for p in sorted(OUT.iterdir()) if p.is_file()))
    pd.set_option('display.width', 200); print(cfg.to_string()); print('max fit-fold mean gap after LEACE', r.fit_mean_gap_after.max())
    print('E2_LEACE_COMPLETE')

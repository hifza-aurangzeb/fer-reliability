"""Paper A - continuous perturbation (test-time-augmentation) baseline for qCV.

Question (co-supervisor point 2; reviewer M4): qCV is the sign persistence of a class-pair logit margin
across 35 perturbed views. Does it add pair-error information beyond CONTINUOUS uncertainty statistics
computed from exactly the same 35 views, or is it a coarse version of TTA uncertainty?

Design (seed-42 reference checkpoints, frozen severity-2 bank, the 15 primary cells, R03 folds; nothing is
retrained, no new inference). Family weights 1/5 as in qCV (stochastic families averaged over 16 draws).
For each label-grounded record (image i, pair j), with oriented margin o = sign(clean margin) * perturbed margin:
  tta_margin_mean : family-weighted mean of o across views
  tta_margin_sd   : family-weighted standard deviation of o across views
  tta_entropy     : entropy (nats) of the family-weighted mean softmax over the 35 views (image level)
Models (same logistic specification, standardization, pair one-hot and folds as D1/R03):
  M0        : conventional baseline (D1)
  MCV       : M0 + qCV                                  (reproduces D1 seed 42 - gate)
  MTTA      : M0 + the three TTA features
  MTTA+CV   : MTTA + qCV
Primary contrast: dLL = LL(MTTA+CV) - LL(MTTA)  (does qCV add beyond continuous TTA?)
Secondary, descriptive: LL(MTTA) - LL(M0) (value of TTA alone).

Gate (must pass before any TTA result is computed): (A) re-assembled qCV equals the frozen qCV in all 15 cells
(max |diff| <= 1e-7); (B) refitted MCV - M0 cell effects equal D1 CELL_RESULTS seed 42 to 1e-5.
AMENDMENT V1.1 (2026-12-16, before any TTA result was computed): V1 stopped at gate B with max |diff| 1.1e-6
(qCV gate A exact, 0.0 in all 15 cells). The D1 logistic fits use lbfgs with its default tol 1e-4, so solver
paths differ at ~1e-6 across BLAS threading/builds; 1e-9 was not an attainable reproduction criterion. The
tolerance is set to 1e-5, the paper's display resolution (x10^-3, two decimals). Nothing else changed.

Decision rule, fixed before results were seen (same form as D1/D3), ALL endpoint primary, LOW25 secondary:
qCV ADDS BEYOND TTA if >= 4/5 configurations have a negative primary contrast AND the equal-configuration
bootstrap 95% interval lies below zero. Otherwise: qCV's incremental information is not separable from
continuous TTA statistics on the same views. Either outcome is reported in the paper.

Compute cost (reported, not tested): qCV and TTA both need 1 clean + 35 perturbed forward passes per image
from one trained model; the five-member ensemble needs 5 forward passes but 5 trained models.
"""
from pathlib import Path
from itertools import combinations
import importlib.util, hashlib, json, platform, sys
import numpy as np, pandas as pd, scipy, sklearn
from sklearn.preprocessing import StandardScaler

FER = Path('/home/hifza/FER_2026_ANALYSIS')
DAY6 = FER/'day6_pairwise_risk_transfer'
D1_PATH = DAY6/'PaperA_D1_FiveSeed_PairError_V1.py'
D1_SHA = '14f9f4b8e623fcb1c6917be34b9f8368158f878677ad24f0a2d4fa426847eb76'
D1_OUT = FER/'PAPER_A_DERIVED_WORKSPACE/FIVE_SEED_EXTENSION_V1/D1_FIVE_SEED_PAIR_ERROR_V1'
FROZEN_BANK = DAY6/'results/stage2_target_qcv'
MANIFEST = DAY6/'stage1_config_manifest.json'
OUT = FER/'PAPER_A_DERIVED_WORKSPACE/TTA_BASELINE_V1_1'
RULES = {'absolute_pair_margin': 'abs_logit_margin', 'msp': 'max_softmax', 'entropy': 'entropy_nats',
         'top2_margin': 'prob_top1_minus_top2', 'low25': 'cell_rank_floor'}
SEED = 20261216
PAIRS = np.array(list(combinations(range(7), 2)))
DET = ['gaussian_blur', 'brightness', 'jpeg']; STO = ['gaussian_noise', 'random_occlusion']
NAMESPACE = 'FER2026_CV_STAGE1_V1'
TTA = ['tta_margin_mean', 'tta_margin_sd', 'tta_entropy']

def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()

def require(x, m):
    if not x: raise RuntimeError(m)

def softmax(z):
    z = z - z.max(1, keepdims=True); e = np.exp(z); return e/e.sum(1, keepdims=True)

def load_cond(directory, clean_paths, clean_labels, n, source, target, ckpt, mode, draw):  # as D3, sev 2
    lg = np.load(directory/'logits.npy', allow_pickle=False).astype(np.float64)
    m = pd.read_csv(directory/'sample_metrics.csv', usecols=['path', 'label'])
    md = json.loads((directory/'run_metadata.json').read_text())
    require(lg.shape == (n, 7) and m.path.astype(str).tolist() == clean_paths and np.array_equal(m.label.to_numpy(np.int64), clean_labels), f'{directory}: alignment')
    chk = [md.get('train_domain') == source, md.get('eval_domain') == target, md.get('stage2_family_mode') == mode,
           md.get('stage2_target_labels_used_in_qcv') is False, str(Path(md['checkpoint']).resolve()) == ckpt]
    if mode == 'stochastic': chk += [int(md.get('stage1_draw_index', -1)) == draw, md.get('stage1_seed_namespace') == NAMESPACE]
    require(all(chk), f'{directory}: metadata integrity {chk}')
    return lg

def views(bank, model, source, target, n, ckpt):
    cdir = FER/'day4_ccdea/embeddings'/model/f'train_{source}'/f'eval_{target}'
    clean = np.load(cdir/'logits.npy', allow_pickle=False).astype(np.float64)
    cm = pd.read_csv(cdir/'sample_metrics.csv'); cp = cm.path.astype(str).tolist(); cl = cm.label.to_numpy(np.int64)
    fam = {}
    for k in DET:
        fam[k] = [load_cond(bank/'deterministic'/model/f'train_{source}'/f'eval_{target}'/f'{k}_s2', cp, cl, n, source, target, ckpt, 'deterministic', None)]
    for k in STO:
        fam[k] = [load_cond(bank/f'draw_{dr:02d}'/model/f'train_{source}'/f'eval_{target}'/f'{k}_s2', cp, cl, n, source, target, ckpt, 'stochastic', dr) for dr in range(16)]
    return clean, fam

def features(clean, fam):
    """Family-weighted qCV (re-assembled) and the three continuous TTA statistics, per image x 21 pairs."""
    a, b = PAIRS[:, 0], PAIRS[:, 1]
    cm = clean[:, a] - clean[:, b]; s = np.sign(cm)
    w = 1.0/len(fam); q = 0; m1 = 0; m2 = 0; pbar = 0
    for k, vs in fam.items():
        o = np.stack([s*(v[:, a] - v[:, b]) for v in vs])            # draws x n x 21
        q = q + w*(o > 0).mean(0); m1 = m1 + w*o.mean(0); m2 = m2 + w*(o**2).mean(0)
        pbar = pbar + w*np.mean([softmax(v) for v in vs], axis=0)
    sd = np.sqrt(np.maximum(m2 - m1**2, 0.0))
    ent = -(pbar*np.log(np.clip(pbar, 1e-12, 1))).sum(1)
    return q.astype(np.float32), m1, sd, ent

def fit_oof(frame, d1, extra_sets):
    """Out-of-fold predictions for M0 plus each named extra-feature set (D1 specification)."""
    y = frame.pair_error.to_numpy(int); folds = frame.fold_analysis.to_numpy(int)
    out = {k: np.full(len(y), np.nan) for k in ['M0', *extra_sets]}
    for k in range(5):
        tr = folds != k; te = ~tr
        require(set(y[tr]) == {0, 1} and set(y[te]) == {0, 1}, 'Degenerate fold')
        sc = StandardScaler(); x = frame[d1.BASE].to_numpy(float)
        xt = sc.fit_transform(x[tr]); xv = sc.transform(x[te]); enc = d1.encoder()
        pair = frame[['pair_id']].astype(str); pt = enc.fit_transform(pair.loc[tr]); pv = enc.transform(pair.loc[te])
        require(pt.shape[1] == 21, 'Missing pair category')
        bt = np.column_stack([xt, pt]); bv = np.column_stack([xv, pv])
        out['M0'][te] = d1.fit(bt, bv, y[tr])
        for name, cols in extra_sets.items():
            e = frame[cols].to_numpy(float); se = StandardScaler()
            out[name][te] = d1.fit(np.column_stack([bt, se.fit_transform(e[tr])]), np.column_stack([bv, se.transform(e[te])]), y[tr])
    require(all(np.isfinite(v).all() for v in out.values()), 'Incomplete OOF')
    return out

def boot(frame, d1, p_new, p_ref, rng):
    """SHA256-cluster bootstrap of LL(p_new) - LL(p_ref), identical to D1.cell_bootstrap."""
    return d1.cell_bootstrap(frame, {'MCV': p_new, 'M0': p_ref}, rng)

if __name__ == '__main__':
    print('ENV', sys.executable, 'numpy', np.__version__, 'sklearn', sklearn.__version__, flush=True)
    require(not OUT.exists(), f'Refusing existing output: {OUT}')
    require(sha(D1_PATH) == D1_SHA, 'D1 script hash mismatch')
    spec = importlib.util.spec_from_file_location('d1', D1_PATH); d1 = importlib.util.module_from_spec(spec); spec.loader.exec_module(d1)
    d1.REPS = 10000
    d1.root_sums = d1.sums(d1.check(d1.P/'00_manifest/ROOT_FILE_MANIFEST_SHA256_V2.txt', d1.ROOT_MANIFEST_SHA))
    d1.p2_sums = d1.sums(d1.check(d1.P2/'OUTPUT_SHA256SUMS.txt'))
    d1.hm = pd.read_csv(d1.archive('03_provenance/dataset_integrity/cross_dataset/cross_dataset_perceptual_hash_manifest.csv'), low_memory=False)
    asm = d1.readj(d1.check(d1.A/'ALL75_QCV_ASSEMBLY_SUMMARY_V1.json'))
    d1.assembly = {(r['config'], int(r['seed']), r['target']): r for r in asm['results']}
    clean_s = d1.readj(d1.check(d1.CLEAN, asm['clean_summary_sha256']))
    d1.clean_cells = {(r['task']['config'], int(r['task']['seed']), r['task']['target']): r for r in clean_s['cells']}
    d1.clean_hashes = {r['path']: r['sha256'] for g in clean_s['results'] for r in g['artifacts']}
    sums = dict(reversed(l.split()) for l in (D1_OUT/'OUTPUT_SHA256SUMS.txt').read_text().splitlines() if l.strip())
    require(sha(D1_OUT/'CELL_RESULTS_D1_V1.csv') == sums['CELL_RESULTS_D1_V1.csv'], 'D1 cell results hash mismatch')
    d1cells = pd.read_csv(D1_OUT/'CELL_RESULTS_D1_V1.csv'); d1cells = d1cells[d1cells.seed == 42]
    manifest = json.loads(MANIFEST.read_text())['configurations']
    cells = [(c, t) for c, (_, s) in d1.CONFIG.items() for t in d1.TARGET if t != s]
    require(len(cells) == 15, 'Population mismatch')

    frames = {}; gate = []
    for k, (c, t) in enumerate(cells):
        stem = f'{c}__{t}'; d, i, j, model, source, n = d1.load_reference(c, t)
        z, q = d1.seed_inputs(c, t, 42, d, i, j, model, source, n)
        ckpt = str(Path(manifest[c]['checkpoint']).resolve())
        clean, fam = views(FROZEN_BANK, model, source, t, n, ckpt)
        require(np.allclose(clean, z), f'{stem}: clean logits differ from D1 inputs')
        qa, m1, sd, ent = features(clean, fam)
        gA = float(np.nanmax(np.abs(qa - q['qcv'])))
        f = d1.build_seed_frame(d, z, q, i, j, RULES)
        f['tta_margin_mean'] = m1[i, j]; f['tta_margin_sd'] = sd[i, j]; f['tta_entropy'] = ent[i]
        require(np.isfinite(f[TTA].to_numpy(float)).all(), f'{stem}: nonfinite TTA features')
        pred = fit_oof(f, d1, {'MCV': ['qcv'], 'MTTA': TTA, 'MTTA_CV': TTA+['qcv']})
        y = f.pair_error.to_numpy(int); low = f.low25.to_numpy(bool)
        gB = 0.0
        for ep, mk in [('ALL', np.ones(len(y), bool)), ('LOW25', low)]:
            est = float((d1.loss(y, pred['MCV']) - d1.loss(y, pred['M0']))[mk].mean())
            ref = float(d1cells[(d1cells.config == c) & (d1cells.target == t) & (d1cells.endpoint == ep)].delta_LL.iloc[0])
            gB = max(gB, abs(est - ref))
        gate.append({'cell': stem, 'qcv_reassembly_max_abs_diff': gA, 'mcv_m0_vs_D1_max_abs_diff': gB, 'PASS': gA <= 1e-7 and gB <= 1e-5})
        frames[stem] = (f, pred, k)
        print(f'GATE {stem}: qcv {gA:.1e}  D1 {gB:.1e}', flush=True)
    require(all(g['PASS'] for g in gate), 'GATE FAILED - nothing computed')
    print('TTA_GATE_PASS', flush=True)
    OUT.mkdir(parents=True)
    pd.DataFrame(gate).to_csv(OUT/'GATE_TTA_V1_1.csv', index=False)

    rows = []; bootarr = {}
    contrasts = {'qCV_beyond_TTA': ('MTTA_CV', 'MTTA'), 'TTA_beyond_M0': ('MTTA', 'M0'), 'qCV_beyond_M0': ('MCV', 'M0')}
    for stem, (f, pred, k) in frames.items():
        c, t = stem.split('__'); y = f.pair_error.to_numpy(int)
        for ci, (name, (a, b)) in enumerate(contrasts.items()):
            est, bs = boot(f, d1, pred[a], pred[b], np.random.default_rng(np.random.SeedSequence([SEED, ci, k])))
            bootarr[(name, stem)] = bs
            for e, ep in enumerate(['ALL', 'LOW25']):
                lo, hi = np.quantile(bs[:, e], [.025, .975])
                rows.append({'contrast': name, 'config': c, 'target': t, 'endpoint': ep, 'delta_LL': est[ep], 'ci_low': float(lo), 'ci_high': float(hi)})
    cr = pd.DataFrame(rows); cr.to_csv(OUT/'CELL_RESULTS_TTA_V1_1.csv', index=False)

    summ = []
    for name in contrasts:
        for e, ep in enumerate(['ALL', 'LOW25']):
            conf = []; arrs = []
            for c in d1.CONFIG:
                stems = [f'{cc}__{t}' for cc, t in cells if cc == c]
                arr = np.mean([bootarr[(name, s)][:, e] for s in stems], axis=0); arrs.append(arr)
                est = float(cr[(cr.contrast == name) & (cr.config == c) & (cr.endpoint == ep)].delta_LL.mean())
                conf.append({'delta_LL': est, 'boot_var': float(arr.var(ddof=1))})
            sub = pd.DataFrame(conf); eq = np.mean(arrs, axis=0); lo, hi = np.quantile(eq, [.025, .975])
            rm = d1.reml_hk(sub.delta_LL, sub.boot_var); neg = int((sub.delta_LL < 0).sum())
            summ.append({'contrast': name, 'endpoint': ep, 'configs_negative': neg,
                         'cells_negative': int((cr[(cr.contrast == name) & (cr.endpoint == ep)].delta_LL < 0).sum()),
                         'equal_config_mean': float(sub.delta_LL.mean()), 'eq_ci_low': float(lo), 'eq_ci_high': float(hi),
                         **{'reml_'+k: float(v) for k, v in rm.items()},
                         'RULE_MET': bool(neg >= 4 and hi < 0) if name == 'qCV_beyond_TTA' else None})
    sm = pd.DataFrame(summ); sm.to_csv(OUT/'SUMMARY_TTA_V1_1.csv', index=False)
    np.savez_compressed(OUT/'BOOTSTRAP_TTA_V1_1.npz', **{f'{a}__{s}': v for (a, s), v in bootarr.items()})
    (OUT/'PROTOCOL_TTA_V1_1.json').write_text(json.dumps({'question': 'qCV beyond continuous TTA statistics on the same 35 views',
        'rule': __doc__.split('Decision rule')[1].split('Compute cost')[0].strip(), 'tta_features': TTA, 'bootstrap_reps': d1.REPS,
        'bootstrap_seed': SEED, 'd1_sha256': D1_SHA, 'script_sha256': sha(Path(__file__)), 'python': platform.python_version(),
        'numpy': np.__version__, 'pandas': pd.__version__, 'scipy': scipy.__version__, 'sklearn': sklearn.__version__}, indent=2)+'\n')
    (OUT/'OUTPUT_SHA256SUMS.txt').write_text(''.join(f'{sha(p)}  {p.name}\n' for p in sorted(OUT.iterdir()) if p.is_file()))
    pd.set_option('display.width', 250)
    print(sm[['contrast', 'endpoint', 'configs_negative', 'cells_negative', 'equal_config_mean', 'eq_ci_low', 'eq_ci_high',
              'reml_mu', 'reml_ci_low', 'reml_ci_high', 'reml_I2', 'RULE_MET']].to_string(index=False))
    print('TTA_BASELINE_COMPLETE')

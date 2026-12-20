"""Paper A - exploratory E1: does the stronger TTA predictor compose (Question 3)?

Pre-registered 2026-12-16 (project doc 14) before any result. Exploratory; reported after the prespecified analysis.
The locked Stage-2E admissibility rule is applied unchanged (code copied from stage2e_pair_calibration.py,
SHA256 3948553f...749f): per class-pair unit, out-of-fold pair-error probabilities without recalibration;
Brier skill score > 0 against the unit's prevalence baseline AND calibration slope (unpenalized logistic fit of the
outcome on logit(p), p clipped to [1e-6, 1-1e-6]) in [0.5, 1.5]. A cell composes if 21/21 units are admissible.

Gates (all must pass before any TTA admissibility is used):
 G1  the copied rule applied to the frozen R02 qCV predictions (stage2c OOF) reproduces stage2e_pair_calibration.csv
     unit by unit (admissible flag identical in all 315 units; BSS and slope to 1e-6) -> 257/315.
 G2  unit sizes N equal the frozen support audit for all 315 units.
 G3  the TTA pipeline gates (qCV re-assembly 1e-7; refitted R03 MCV-M0 effects vs D1 seed 42 to 1e-5).
Reported (R03 folds, same specification as the TTA baseline): admissible units /315 and complete cells /15 for
MCV (qCV) and MTTA (TTA), side by side, plus MTTA+qCV for information. No threshold beyond the locked rule.
"""
from pathlib import Path
import importlib.util, hashlib, itertools, json, platform, warnings
import numpy as np, pandas as pd, sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

TTA_PATH = Path('/home/hifza/paperA_tta/PaperA_TTA_Baseline_V1_1.py')
TTA_SHA = '37bd2d687a4cf9d24b8845e2381cbc45991ccbcaaf48f8234691f72c750a6cd5'
ROOT = Path('/home/hifza/FER_2026_ANALYSIS/day6_pairwise_risk_transfer')
R02_OOF = ROOT/'results/stage2c_oof_m0_vs_mcv'
LOCKED = ROOT/'results/stage2e_pair_calibration/stage2e_pair_calibration.csv'
SUPPORT = ROOT/'results/stage2e0_pair_support_audit/stage2e0_pair_support.csv'
OUT = Path('/home/hifza/FER_2026_ANALYSIS/PAPER_A_DERIVED_WORKSPACE/E1_TTA_COMPOSITION_V1_2')
PROBABILITY_CLIP, SLOPE_MIN, SLOPE_MAX = 1e-6, 0.5, 1.5

def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()

def require(x, m):
    if not x: raise RuntimeError(m)

def brier_metrics(y, p):                                   # copied from stage2e
    y = np.asarray(y, dtype=np.float64); p = np.asarray(p, dtype=np.float64)
    prevalence = float(y.mean()); brier = float(np.mean((p - y) ** 2)); baseline = float(np.mean((prevalence - y) ** 2))
    bss = float(1.0 - brier / baseline) if baseline > 0.0 else float('nan')
    return prevalence, brier, baseline, bss

def calibration_intercept_slope(y, p):                     # copied from stage2e
    y = np.asarray(y, dtype=np.int64)
    if np.unique(y).size != 2: return float('nan'), float('nan'), 'DEGENERATE_OUTCOME'
    c = np.clip(np.asarray(p, dtype=np.float64), PROBABILITY_CLIP, 1.0 - PROBABILITY_CLIP)
    lp = np.log(c / (1.0 - c)).reshape(-1, 1)
    model = LogisticRegression(penalty='none', solver='lbfgs', fit_intercept=True, max_iter=10000)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always', ConvergenceWarning); model.fit(lp, y)
    if [w for w in caught if issubclass(w.category, ConvergenceWarning)]: return float('nan'), float('nan'), 'CONVERGENCE_FAILURE'
    a, b = float(model.intercept_[0]), float(model.coef_[0, 0])
    return (a, b, 'OK') if np.isfinite(a) and np.isfinite(b) else (a, b, 'NONFINITE_FIT')

def unit_admissibility(y, p):
    _, _, _, bss = brier_metrics(y, p); _, slope, fit = calibration_intercept_slope(y, p)
    ok_b = bool(np.isfinite(bss) and bss > 0.0); ok_s = bool(fit == 'OK' and np.isfinite(slope) and SLOPE_MIN <= slope <= SLOPE_MAX)
    return bss, slope, fit, ok_b and ok_s

def max_clique_size(edges):                                # copied from 04_composition_graph_analysis.py
    eset = {tuple(sorted(e)) for e in edges}
    for k in range(7, 0, -1):
        for comb in itertools.combinations(range(7), k):
            if all(tuple(sorted(e)) in eset for e in itertools.combinations(comb, 2)): return k
    return 1

if __name__ == '__main__':
    require(not OUT.exists(), f'Refusing existing output {OUT}')
    require(sha(TTA_PATH) == TTA_SHA, 'TTA script hash mismatch')
    spec = importlib.util.spec_from_file_location('tta', TTA_PATH); t = importlib.util.module_from_spec(spec); spec.loader.exec_module(t)
    d1s = importlib.util.spec_from_file_location('d1', t.D1_PATH); d1 = importlib.util.module_from_spec(d1s); d1s.loader.exec_module(d1)
    require(sha(t.D1_PATH) == t.D1_SHA, 'D1 hash mismatch')
    d1.root_sums = d1.sums(d1.check(d1.P/'00_manifest/ROOT_FILE_MANIFEST_SHA256_V2.txt', d1.ROOT_MANIFEST_SHA))
    d1.p2_sums = d1.sums(d1.check(d1.P2/'OUTPUT_SHA256SUMS.txt'))
    d1.hm = pd.read_csv(d1.archive('03_provenance/dataset_integrity/cross_dataset/cross_dataset_perceptual_hash_manifest.csv'), low_memory=False)
    asm = d1.readj(d1.check(d1.A/'ALL75_QCV_ASSEMBLY_SUMMARY_V1.json'))
    d1.assembly = {(r['config'], int(r['seed']), r['target']): r for r in asm['results']}
    clean_s = d1.readj(d1.check(d1.CLEAN, asm['clean_summary_sha256']))
    d1.clean_cells = {(r['task']['config'], int(r['task']['seed']), r['task']['target']): r for r in clean_s['cells']}
    d1.clean_hashes = {r['path']: r['sha256'] for g in clean_s['results'] for r in g['artifacts']}
    sums = dict(reversed(l.split()) for l in (t.D1_OUT/'OUTPUT_SHA256SUMS.txt').read_text().splitlines() if l.strip())
    require(sha(t.D1_OUT/'CELL_RESULTS_D1_V1.csv') == sums['CELL_RESULTS_D1_V1.csv'], 'D1 cell results hash')
    d1cells = pd.read_csv(t.D1_OUT/'CELL_RESULTS_D1_V1.csv'); d1cells = d1cells[d1cells.seed == 42]
    manifest = json.loads(t.MANIFEST.read_text())['configurations']
    locked = pd.read_csv(LOCKED, dtype={'pair_id': str}); support = pd.read_csv(SUPPORT, dtype={'pair_id': str})
    require(len(locked) == 315 and int(locked.pair_admissible.sum()) == 257, 'Locked file is not the 257/315 record')
    cells = [(c, tg) for c, (_, s) in d1.CONFIG.items() for tg in d1.TARGET if tg != s]
    require(len(cells) == 15, 'Population mismatch')

    units = []; g1 = []; g3 = []
    for c, tg in cells:
        stem = f'{c}__{tg}'; d, i, j, model, source, n = d1.load_reference(c, tg)
        z, q = d1.seed_inputs(c, tg, 42, d, i, j, model, source, n)
        clean, fam = t.views(t.FROZEN_BANK, model, source, tg, n, str(Path(manifest[c]['checkpoint']).resolve()))
        require(np.allclose(clean, z), stem + ': clean logits differ')
        qa, m1, sd, ent = t.features(clean, fam)
        gA = float(np.nanmax(np.abs(qa - q['qcv'])))
        f = d1.build_seed_frame(d, z, q, i, j, t.RULES)
        f['tta_margin_mean'] = m1[i, j]; f['tta_margin_sd'] = sd[i, j]; f['tta_entropy'] = ent[i]
        # V1.2: D1's p1_saved holds the R03-corrected predictions in the 8 SHA256-affected cells; G1 needs the R02 file the lock used.
        o = pd.read_csv(R02_OOF/f'{stem}_oof_predictions.csv.gz').set_index(d1.KEYS).reindex(pd.MultiIndex.from_frame(d[d1.KEYS])).reset_index()
        require(np.array_equal(o.pair_error.to_numpy(), d.pair_error.to_numpy()), stem + ': R02 OOF outcome mismatch')
        f['p_r02'] = o.p_error_mcv_oof.to_numpy(); f['p1_saved'] = d['p1_saved'].to_numpy(); f['pair_id'] = d['pair_id'].astype(str).to_numpy()
        pred = t.fit_oof(f, d1, {'MCV': ['qcv'], 'MTTA': t.TTA, 'MTTA_CV': t.TTA + ['qcv']})
        y = f.pair_error.to_numpy(int)
        est = float((d1.loss(y, pred['MCV']) - d1.loss(y, pred['M0'])).mean())
        ref = float(d1cells[(d1cells.config == c) & (d1cells.target == tg) & (d1cells.endpoint == 'ALL')].delta_LL.iloc[0])
        g3.append({'cell': stem, 'qcv_reassembly': gA, 'd1_reproduction': abs(est - ref)})
        for pid, idx in f.groupby('pair_id').indices.items():
            yy = y[idx]; row = {'config': c, 'target': tg, 'pair_id': pid, 'N': len(idx)}
            for name, p in [('R02_MCV_frozen', f.p_r02.to_numpy()[idx]), ('R03_MCV_saved', f.p1_saved.to_numpy()[idx]), ('R03_MCV', pred['MCV'][idx]),
                            ('R03_MTTA', pred['MTTA'][idx]), ('R03_MTTA_CV', pred['MTTA_CV'][idx])]:
                bss, slope, fit, ok = unit_admissibility(yy, p)
                row.update({f'{name}_BSS': bss, f'{name}_slope': slope, f'{name}_fit': fit, f'{name}_admissible': ok})
            units.append(row)
        print(f'{stem}: units done', flush=True)
    u = pd.DataFrame(units)
    m = u.merge(locked[['config', 'target', 'pair_id', 'N', 'MCV_BSS', 'MCV_calibration_slope', 'pair_admissible']], on=['config', 'target', 'pair_id'], how='left', suffixes=('', '_locked'))
    require(len(m) == 315 and m.pair_admissible.notna().all(), 'G1: unit join incomplete')
    flags_equal = bool((m.R02_MCV_frozen_admissible == m.pair_admissible.astype(bool)).all())
    dB = float(np.nanmax(np.abs(m.R02_MCV_frozen_BSS - m.MCV_BSS))); dS = float(np.nanmax(np.abs(m.R02_MCV_frozen_slope - m.MCV_calibration_slope)))
    print(f'G1 diagnostics: flags identical={flags_equal}  max|dBSS|={dB:.2e}  max|dslope|={dS:.2e}', flush=True)
    # AMENDMENT V1.1 (before any TTA admissibility was viewed): V1 required slope agreement to 1e-6, but the slope is an
    # iterative lbfgs fit (tol 1e-4) whose solution varies at ~1e-5 across runs; G1 is the unit-by-unit flag identity
    # (the locked decision) plus closed-form BSS agreement to 1e-6; slope agreement to 1e-3 (far inside the [0.5,1.5] margins).
    G1 = flags_equal and dB <= 1e-9 and dS <= 1e-3
    ms = u.merge(support[['config', 'target', 'pair_id', 'N']], on=['config', 'target', 'pair_id'], suffixes=('', '_support'))
    G2 = len(ms) == 315 and bool((ms.N == ms.N_support).all())
    g3 = pd.DataFrame(g3); G3 = bool((g3.qcv_reassembly <= 1e-7).all() and (g3.d1_reproduction <= 1e-5).all())
    print(f'GATES  G1 rule reproduction={G1} (R02 admissible {int(m.R02_MCV_frozen_admissible.sum())}/315)  G2 unit sizes={G2}  G3 pipeline={G3}', flush=True)
    require(G1 and G2 and G3, 'GATE FAILED - nothing reported')
    OUT.mkdir(parents=True)
    u.to_csv(OUT/'E1_UNIT_ADMISSIBILITY_V1.csv', index=False); g3.to_csv(OUT/'E1_GATES_V1.csv', index=False)
    summ = []
    for name in ['R02_MCV_frozen', 'R03_MCV_saved', 'R03_MCV', 'R03_MTTA', 'R03_MTTA_CV']:
        cellrows = []
        for (c, tg), g in u.groupby(['config', 'target']):
            edges = [tuple(map(int, p.split('_'))) for p, ok in zip(g.pair_id, g[f'{name}_admissible']) if ok]
            cellrows.append({'model': name, 'config': c, 'target': tg, 'admissible': len(edges), 'complete': len(edges) == 21, 'clique': max_clique_size(edges)})
        cr = pd.DataFrame(cellrows); cr.to_csv(OUT/f'E1_CELLS_{name}_V1.csv', index=False)
        summ.append({'model': name, 'admissible_units': int(u[f'{name}_admissible'].sum()), 'complete_cells': int(cr.complete.sum()),
                     'cells_clique_ge6': int((cr.clique >= 6).sum()), 'BSS_positive_units': int((u[f'{name}_BSS'] > 0).sum()),
                     'slope_in_range_units': int(u[f'{name}_slope'].between(SLOPE_MIN, SLOPE_MAX).sum())})
    sm = pd.DataFrame(summ); sm.to_csv(OUT/'E1_SUMMARY_V1.csv', index=False)
    (OUT/'E1_PROTOCOL_V1.json').write_text(json.dumps({'rule': 'locked Stage-2E: BSS>0 and slope in [0.5,1.5]; cell composes at 21/21',
        'gates': {'G1': G1, 'G2': G2, 'G3': G3}, 'tta_sha256': TTA_SHA, 'script_sha256': sha(Path(__file__)),
        'python': platform.python_version(), 'numpy': np.__version__, 'sklearn': sklearn.__version__}, indent=2) + '\n')
    (OUT/'OUTPUT_SHA256SUMS.txt').write_text(''.join(f'{sha(p)}  {p.name}\n' for p in sorted(OUT.iterdir()) if p.is_file()))
    print(sm.to_string(index=False)); print('E1_COMPLETE')

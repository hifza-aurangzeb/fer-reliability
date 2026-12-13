"""Paper A - sensitivity of the incremental qCV effect to excluding the ExpW target (POST HOC).

Why: ExpW contributes 87-95% of the equal-cell effect (D1) and 81-91% (D3). Reviewers will ask whether
any effect remains on the other targets. This analysis was NOT pre-registered; it is reported as a
post hoc sensitivity analysis and cannot replace the primary result.

What: re-pools the SAVED results of D1 (five seeds, R03 folds) and D3 (severities 1 and 3) with the ExpW
cells removed. No model is refitted and no new bootstrap is drawn. It reuses
  * CELL_RESULTS_*.csv          per-cell point estimates (record-weighted cell means)
  * BOOTSTRAP_*.npz             the saved 10,000 SHA256-cluster bootstrap replicates per cell
with the original estimands: configuration effect = equal-target mean of cell effects (now 2 targets per
configuration instead of 3), configuration variance = variance of the replicate-wise mean, pooled with the
same REML + Hartung-Knapp code as D1.

Gate (must pass before any ExpW-excluded number is computed): rebuilding the published all-target
configuration and pooled results from the same files must reproduce SEED_SUMMARY_D1_V1.csv and
SEVERITY_SUMMARY_D3_V1.csv to 1e-9.

Decision rule, fixed here before results were seen (same form as D1/D3), applied per seed/severity and
endpoint to the ExpW-excluded population: SUPPORTED if >= 4/5 configurations are negative AND the
equal-configuration bootstrap 95% interval lies below zero. Otherwise NOT SUPPORTED. Either outcome is
reported in the paper.
"""
import hashlib, json, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats

W = Path('/home/hifza/FER_2026_ANALYSIS/PAPER_A_DERIVED_WORKSPACE')
D1 = W/'FIVE_SEED_EXTENSION_V1/D1_FIVE_SEED_PAIR_ERROR_V1'
D3 = W/'D3_SEVERITY_V1/ANALYSIS_V1'
OUT = W/'NON_EXPW_SENSITIVITY_V1'
EXCLUDE = 'expw'
EPS = ['ALL', 'LOW25']

def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()

def check(folder, name):
    sums = dict(reversed(l.split()) for l in (folder/'OUTPUT_SHA256SUMS.txt').read_text().splitlines() if l.strip())
    p = folder/name
    if sha(p) != sums[name]: sys.exit(f'HASH MISMATCH {p}')
    return p

def reml_hk(y, v):  # identical to D1 v1.1
    y = np.asarray(y, float); v = np.asarray(v, float); k = len(y); tau2 = max(0., np.var(y, ddof=1)-v.mean())
    for _ in range(500):
        w = 1/(v+tau2); mu = np.sum(w*y)/w.sum()
        new = max(0., np.sum(w**2*((y-mu)**2-v))/np.sum(w**2)+1/w.sum())
        if abs(new-tau2) < 1e-14: tau2 = new; break
        tau2 = new
    w = 1/(v+tau2); mu = np.sum(w*y)/w.sum()
    se = np.sqrt(np.sum(w*(y-mu)**2)/((k-1)*w.sum())); t = stats.t.ppf(.975, k-1)
    pi = stats.t.ppf(.975, k-2)*np.sqrt(tau2+se**2)
    Q = np.sum((y-mu)**2/v); I2 = max(0., (Q-(k-1))/Q)*100 if Q > 0 else 0.
    return dict(mu=mu, ci_low=mu-t*se, ci_high=mu+t*se, pi_low=mu-pi, pi_high=mu+pi, tau2=tau2, I2=I2)

def pool(cr, boot, unit_col, unit, key, keep):
    rows = []
    for e, ep in enumerate(EPS):
        conf = []; arrs = []
        for c in sorted(cr.config.unique()):
            sub = cr[(cr[unit_col] == unit) & (cr.config == c) & (cr.endpoint == ep) & cr.target.isin(keep)]
            arr = np.mean([boot[key(unit, f'{c}__{t}')][:, e] for t in sub.target], axis=0); arrs.append(arr)
            lo, hi = np.quantile(arr, [.025, .975])
            conf.append(dict(config=c, delta_LL=float(sub.delta_LL.mean()), ci_low=float(lo), ci_high=float(hi), boot_var=float(arr.var(ddof=1))))
        cf = pd.DataFrame(conf); eq = np.mean(arrs, axis=0); lo, hi = np.quantile(eq, [.025, .975])
        rm = reml_hk(cf.delta_LL, cf.boot_var); npos = int((cf.delta_LL < 0).sum())
        cells = cr[(cr[unit_col] == unit) & (cr.endpoint == ep) & cr.target.isin(keep)]
        rows.append({unit_col: unit, 'endpoint': ep, 'cells': len(cells), 'cells_negative': int((cells.delta_LL < 0).sum()),
                     'configs_negative': npos, 'configs_ci_below_zero': int((cf.ci_high < 0).sum()),
                     'equal_config_mean': float(cf.delta_LL.mean()), 'eq_ci_low': float(lo), 'eq_ci_high': float(hi),
                     **{'reml_'+k: float(v) for k, v in rm.items()}, 'SUPPORTED': bool(npos >= 4 and hi < 0),
                     'configs': cf.to_dict('records')})
    return rows

if __name__ == '__main__':
    if OUT.exists(): sys.exit(f'Refusing existing output {OUT}')
    c1 = pd.read_csv(check(D1, 'CELL_RESULTS_D1_V1.csv')); b1 = dict(np.load(check(D1, 'BOOTSTRAP_D1_V1.npz')))
    s1 = pd.read_csv(check(D1, 'SEED_SUMMARY_D1_V1.csv'))
    c3 = pd.read_csv(check(D3, 'CELL_RESULTS_D3_V1.csv')); b3 = dict(np.load(check(D3, 'BOOTSTRAP_D3_V1.npz')))
    s3 = pd.read_csv(check(D3, 'SEVERITY_SUMMARY_D3_V1.csv'))
    k1 = lambda s, stem: f'{s}__{stem}'; k3 = lambda s, stem: f's{s}__{stem}'
    all_t = sorted(set(c1.target)); keep = [t for t in all_t if t != EXCLUDE]
    assert EXCLUDE in all_t and len(keep) == 3, all_t

    # ---- gate: reproduce published all-target pooled results ----
    worst = 0.
    for s in sorted(c1.seed.unique()):
        for r in pool(c1, b1, 'seed', s, k1, all_t):
            ref = s1[(s1.seed == s) & (s1.endpoint == r['endpoint'])].iloc[0]
            for k in ['equal_config_mean', 'eq_ci_low', 'eq_ci_high', 'reml_mu', 'reml_ci_low', 'reml_ci_high', 'reml_pi_low', 'reml_pi_high']:
                worst = max(worst, abs(r[k]-ref[k]))
    for s in sorted(c3.severity.unique()):
        for r in pool(c3, b3, 'severity', s, k3, all_t):
            ref = s3[(s3.severity == s) & (s3.endpoint == r['endpoint'])].iloc[0]
            for k in ['equal_config_mean', 'eq_ci_low', 'eq_ci_high', 'reml_mu', 'reml_ci_low', 'reml_ci_high']:
                worst = max(worst, abs(r[k]-ref[k]))
    print(f'GATE max abs difference vs published summaries: {worst:.3e}')
    if worst > 1e-9: sys.exit('GATE FAILED - reconstruction does not match published results; nothing computed.')
    print('GATE_PASS')

    # ---- ExpW-excluded analysis ----
    res = [r | {'analysis': 'D1_seed'} for s in sorted(c1.seed.unique()) for r in pool(c1, b1, 'seed', s, k1, keep)]
    res += [r | {'analysis': 'D3_severity'} for s in sorted(c3.severity.unique()) for r in pool(c3, b3, 'severity', s, k3, keep)]
    OUT.mkdir(parents=True)
    flat = pd.DataFrame([{k: v for k, v in r.items() if k != 'configs'} for r in res])
    flat.to_csv(OUT/'NON_EXPW_SUMMARY_V1.csv', index=False)
    pd.DataFrame([dict(analysis=r['analysis'], unit=r.get('seed', r.get('severity')), endpoint=r['endpoint'], **c)
                  for r in res for c in r['configs']]).to_csv(OUT/'NON_EXPW_CONFIG_V1.csv', index=False)
    (OUT/'PROTOCOL_NON_EXPW_V1.json').write_text(json.dumps({'status': 'POST HOC sensitivity analysis', 'excluded_target': EXCLUDE,
        'targets_kept': keep, 'rule': __doc__.split('Decision rule')[1].strip(), 'gate_max_abs_diff': worst,
        'script_sha256': sha(__file__), 'inputs': {str(p): sha(p) for p in [D1/'CELL_RESULTS_D1_V1.csv', D1/'BOOTSTRAP_D1_V1.npz', D3/'CELL_RESULTS_D3_V1.csv', D3/'BOOTSTRAP_D3_V1.npz']}}, indent=2)+'\n')
    (OUT/'OUTPUT_SHA256SUMS.txt').write_text(''.join(f'{sha(p)}  {p.name}\n' for p in sorted(OUT.iterdir()) if p.is_file()))
    pd.set_option('display.width', 250)
    print(flat[['analysis', 'seed', 'severity', 'endpoint', 'cells', 'cells_negative', 'configs_negative', 'equal_config_mean', 'eq_ci_low', 'eq_ci_high',
                'reml_mu', 'reml_ci_low', 'reml_ci_high', 'reml_pi_low', 'reml_pi_high', 'reml_I2', 'SUPPORTED']].to_string(index=False))
    print('NON_EXPW_COMPLETE')

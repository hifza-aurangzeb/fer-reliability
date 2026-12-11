"""Paper A, experiment D3: perturbation-severity sensitivity of the incremental
pair-error information of qCV (MCV vs M0), reference checkpoints (seed 42).

CPU only. Reuses the validated D1 functions (imported from the hash-checked D1
script), the R03 SHA256-grouped folds, the frozen feature/LOW25 rules, and the
10,000-replicate SHA256-cluster bootstrap. Only qCV changes: it is rebuilt from
the locked severity-1 (milder) and severity-3 (stronger) intervention banks with
the frozen assembler rule (sign agreement of clean vs perturbed pair margin;
16 draws averaged within noise/occlusion; equal family weights).

Gate A: the assembler re-implementation applied to the frozen severity-2 bank
must reproduce the frozen seed-42 qCV matrices in all 15 cells (|diff| <= 1e-7).

Pre-registered decision rule (fixed 2026-12-10, before any s1/s3 result is seen):
  For severity s in {1,3}, endpoint ALL: PASS_s if >=4/5 configurations have a
  negative delta LL and the equal-configuration 95% bootstrap CI upper bound < 0.
  D3 ROBUST if PASS_1 and PASS_3. LOW25 evaluated identically (secondary).
  Severity-specific REML/HK pooling, cell counts, qCV ceiling rates and
  rank agreement with severity 2 are descriptive.
"""
from pathlib import Path
from itertools import combinations
import importlib.util, hashlib, json, platform, sys
import numpy as np, pandas as pd, scipy, sklearn
from scipy import stats

FER = Path('${HOME}/FER_2026_ANALYSIS')
DAY6 = FER/'day6_pairwise_risk_transfer'
D1_PATH = DAY6/'PaperA_D1_FiveSeed_PairError_V1.py'
D1_SHA = '14f9f4b8e623fcb1c6917be34b9f8368158f878677ad24f0a2d4fa426847eb76'
D3 = FER/'PAPER_A_DERIVED_WORKSPACE/D3_SEVERITY_V1'
FROZEN_BANK = DAY6/'results/stage2_target_qcv'
MANIFEST = DAY6/'stage1_config_manifest.json'
OUT = D3/'ANALYSIS_V1'
RULES = {'absolute_pair_margin':'abs_logit_margin','msp':'max_softmax','entropy':'entropy_nats',
         'top2_margin':'prob_top1_minus_top2','low25':'cell_rank_floor'}
SEVERITIES = [1, 3]
SEED = 20261211
PAIRS = np.array(list(combinations(range(7), 2)))
DET = ['gaussian_blur', 'brightness', 'jpeg']; STO = ['gaussian_noise', 'random_occlusion']
NAMESPACE = 'FER2026_CV_STAGE1_V1'

def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()

def require(x, m):
    if not x: raise RuntimeError(m)

require(sha(D1_PATH) == D1_SHA, 'D1 script hash mismatch')
spec = importlib.util.spec_from_file_location('d1', D1_PATH); d1 = importlib.util.module_from_spec(spec); spec.loader.exec_module(d1)
d1.REPS = 10000

def preserve(clean, pert):
    a, b = PAIRS[:, 0], PAIRS[:, 1]
    return (((clean[:, a] - clean[:, b]) * (pert[:, a] - pert[:, b])) > 0).astype(np.float32)

def load_cond(directory, clean_paths, clean_labels, n, source, target, ckpt, mode, draw, sev):
    lg = np.load(directory/'logits.npy', allow_pickle=False).astype(np.float64)
    m = pd.read_csv(directory/'sample_metrics.csv', usecols=['path', 'label'])
    md = json.loads((directory/'run_metadata.json').read_text())
    require(lg.shape == (n, 7) and m.path.astype(str).tolist() == clean_paths and np.array_equal(m.label.to_numpy(np.int64), clean_labels), f'{directory}: alignment')
    chk = [md.get('train_domain') == source, md.get('eval_domain') == target, md.get('stage2_family_mode') == mode,
           md.get('stage2_target_labels_used_in_qcv') is False, str(Path(md['checkpoint']).resolve()) == ckpt]
    if sev is not None: chk.append(md.get('d3_severity') == sev)
    if mode == 'stochastic': chk += [int(md.get('stage1_draw_index', -1)) == draw, md.get('stage1_seed_namespace') == NAMESPACE]
    require(all(chk), f'{directory}: metadata integrity {chk}')
    return lg

def assemble(bank, model, source, target, sev, n, ckpt, d3_sev):
    cdir = FER/'day4_ccdea/embeddings'/model/f'train_{source}'/f'eval_{target}'
    clean = np.load(cdir/'logits.npy', allow_pickle=False).astype(np.float64)
    cm = pd.read_csv(cdir/'sample_metrics.csv'); cp = cm.path.astype(str).tolist(); cl = cm.label.to_numpy(np.int64)
    fam = {}
    for k in DET:
        fam[k] = preserve(clean, load_cond(bank/'deterministic'/model/f'train_{source}'/f'eval_{target}'/f'{k}_s{sev}', cp, cl, n, source, target, ckpt, 'deterministic', None, d3_sev))
    for k in STO:
        acc = np.zeros((n, 21), np.float32)
        for dr in range(16):
            acc += preserve(clean, load_cond(bank/f'draw_{dr:02d}'/model/f'train_{source}'/f'eval_{target}'/f'{k}_s{sev}', cp, cl, n, source, target, ckpt, 'stochastic', dr, d3_sev))
        fam[k] = acc/16.0
    q = (fam['gaussian_blur'] + fam['gaussian_noise'] + fam['brightness'] + fam['jpeg'] + fam['random_occlusion'])/5.0
    q = q.astype(np.float32)
    require(np.all((q >= -1e-8) & (q <= 1 + 1e-8)), 'qCV outside [0,1]')
    return q

if __name__ == '__main__':
    require(not OUT.exists(), f'Refusing existing output: {OUT}')
    # ---- set up the D1 module exactly as its own main block does ----
    d1.root_sums = d1.sums(d1.check(d1.P/'00_manifest/ROOT_FILE_MANIFEST_SHA256_V2.txt', d1.ROOT_MANIFEST_SHA))
    d1.p2_sums = d1.sums(d1.check(d1.P2/'OUTPUT_SHA256SUMS.txt'))
    d1.hm = pd.read_csv(d1.archive('03_provenance/dataset_integrity/cross_dataset/cross_dataset_perceptual_hash_manifest.csv'), low_memory=False)
    asm = d1.readj(d1.check(d1.A/'ALL75_QCV_ASSEMBLY_SUMMARY_V1.json'))
    d1.assembly = {(r['config'], int(r['seed']), r['target']): r for r in asm['results']}
    clean = d1.readj(d1.check(d1.CLEAN, asm['clean_summary_sha256']))
    d1.clean_cells = {(r['task']['config'], int(r['task']['seed']), r['task']['target']): r for r in clean['cells']}
    d1.clean_hashes = {r['path']: r['sha256'] for g in clean['results'] for r in g['artifacts']}
    manifest = json.loads(MANIFEST.read_text())['configurations']
    cells = [(c, t) for c, (_, s) in d1.CONFIG.items() for t in d1.TARGET if t != s]
    require(len(cells) == 15, 'Population mismatch')

    refs = {}; gate = []
    for c, t in cells:                                  # Gate A on severity 2
        stem = f'{c}__{t}'; d, i, j, model, source, n = d1.load_reference(c, t)
        z, q = d1.seed_inputs(c, t, 42, d, i, j, model, source, n)
        ckpt = str(Path(manifest[c]['checkpoint']).resolve())
        q2 = assemble(FROZEN_BANK, model, source, t, 2, n, ckpt, None)
        diff = float(np.nanmax(np.abs(q2 - q['qcv'])))
        gate.append({'cell': stem, 'max_abs_diff_vs_frozen_qcv': diff, 'PASS': diff <= 1e-7})
        refs[stem] = (d, i, j, model, source, n, z, q, ckpt)
        print(f'GATE_A {stem}: max|q2-frozen|={diff:.2e}', flush=True)
    require(all(g['PASS'] for g in gate), 'Gate A failed: assembler does not reproduce frozen qCV')
    print('D3_GATE_A_PASS', flush=True)
    OUT.mkdir(parents=True, exist_ok=False)
    pd.DataFrame(gate).to_csv(OUT/'GATE_A_SEV2_REASSEMBLY.csv', index=False)

    cellrows = []; desc = []; boot = {}
    for sev in SEVERITIES:
        bank = D3/'bank'/f'sev{sev}'
        for k, (c, t) in enumerate(cells):
            stem = f'{c}__{t}'; d, i, j, model, source, n, z, q, ckpt = refs[stem]
            qs = assemble(bank, model, source, t, sev, n, ckpt, sev)
            f = d1.build_seed_frame(d, z, {'qcv': qs}, i, j, RULES)
            pred = d1.predict(f)
            est, bs = d1.cell_bootstrap(f, pred, np.random.default_rng(np.random.SeedSequence([SEED, sev, k])))
            boot[(sev, stem)] = bs
            rec = qs[i, j].astype(float); rec2 = q['qcv'][i, j].astype(float)
            desc.append({'severity': sev, 'cell': stem, 'qcv_mean': float(rec.mean()), 'qcv_ceiling_frac': float((rec >= 1 - 1e-9).mean()),
                         'qcv_s2_mean': float(rec2.mean()), 'spearman_vs_s2': float(stats.spearmanr(rec, rec2).statistic)})
            for e, ep in enumerate(['ALL', 'LOW25']):
                mk = np.ones(len(f), bool) if ep == 'ALL' else f.low25.to_numpy(bool)
                lo, hi = np.quantile(bs[:, e], [.025, .975])
                cellrows.append({'severity': sev, 'config': c, 'target': t, 'endpoint': ep, 'records': int(mk.sum()),
                                 'delta_LL': est[ep], 'ci_low': float(lo), 'ci_high': float(hi),
                                 'relative_LL_pct': float(100*est[ep]/d1.loss(f.pair_error.to_numpy(int)[mk], pred['M0'][mk]).mean())})
            print(f'SEV {sev} CELL {stem} ALL {est["ALL"]:+.6f} LOW25 {est["LOW25"]:+.6f} qcv_mean {rec.mean():.4f}', flush=True)
    cr = pd.DataFrame(cellrows); require(len(cr) == 60, 'Incomplete'); cr.to_csv(OUT/'CELL_RESULTS_D3_V1.csv', index=False)
    pd.DataFrame(desc).to_csv(OUT/'QCV_DESCRIPTIVES_D3_V1.csv', index=False)

    conf = []; summ = []; decision = {}
    for sev in SEVERITIES:
        for e, ep in enumerate(['ALL', 'LOW25']):
            arrs = {}
            for c in d1.CONFIG:
                stems = [f'{cc}__{t}' for cc, t in cells if cc == c]
                arr = np.mean([boot[(sev, s)][:, e] for s in stems], axis=0); arrs[c] = arr
                est = float(cr[(cr.severity == sev) & (cr.config == c) & (cr.endpoint == ep)].delta_LL.mean())
                lo, hi = np.quantile(arr, [.025, .975])
                conf.append({'severity': sev, 'config': c, 'endpoint': ep, 'delta_LL': est, 'ci_low': float(lo), 'ci_high': float(hi), 'boot_var': float(arr.var(ddof=1))})
            sub = pd.DataFrame([r for r in conf if r['severity'] == sev and r['endpoint'] == ep])
            eq = np.mean(list(arrs.values()), axis=0); lo, hi = np.quantile(eq, [.025, .975])
            rm = d1.reml_hk(sub.delta_LL, sub.boot_var); npos = int((sub.delta_LL < 0).sum())
            summ.append({'severity': sev, 'endpoint': ep, 'configs_negative': npos, 'configs_ci_below_zero': int((sub.ci_high < 0).sum()),
                         'cells_negative': int((cr[(cr.severity == sev) & (cr.endpoint == ep)].delta_LL < 0).sum()),
                         'equal_config_mean': float(sub.delta_LL.mean()), 'eq_ci_low': float(lo), 'eq_ci_high': float(hi),
                         **{'reml_'+k: float(v) for k, v in rm.items()}, 'PASS': bool(npos >= 4 and hi < 0)})
    pd.DataFrame(conf).to_csv(OUT/'CONFIG_RESULTS_D3_V1.csv', index=False)
    sm = pd.DataFrame(summ); sm.to_csv(OUT/'SEVERITY_SUMMARY_D3_V1.csv', index=False)
    for ep in ['ALL', 'LOW25']:
        p = {int(s): bool(sm[(sm.severity == s) & (sm.endpoint == ep)].PASS.iloc[0]) for s in SEVERITIES}
        decision[ep] = {'pass_by_severity': p, 'ROBUST': all(p.values())}
    (OUT/'DECISION_D3_V1.json').write_text(json.dumps(decision, indent=2)+'\n')
    (OUT/'PROTOCOL_D3_V1.json').write_text(json.dumps({'rule': __doc__.split('Pre-registered decision rule')[1].strip(), 'rules': RULES, 'severities': SEVERITIES,
        'locked_values': {'s1': 'blur r=1.0, noise 0.03, brightness 0.70, jpeg q70, occlusion 0.10', 's3': 'blur r=4.0, noise 0.12, brightness 0.30, jpeg q15, occlusion 0.30',
                          's2_primary': 'blur r=2.0, noise 0.07, brightness 0.50, jpeg q40, occlusion 0.20'},
        'bootstrap_reps': d1.REPS, 'bootstrap_seed': SEED, 'd1_sha256': D1_SHA, 'script_sha256': sha(Path(__file__)),
        'python': platform.python_version(), 'numpy': np.__version__, 'pandas': pd.__version__, 'scipy': scipy.__version__, 'sklearn': sklearn.__version__}, indent=2)+'\n')
    np.savez_compressed(OUT/'BOOTSTRAP_D3_V1.npz', **{f's{s}__{st}': v for (s, st), v in boot.items()})
    (OUT/'INPUT_HASH_LEDGER_D3_V1.json').write_text(json.dumps(d1.ledger, indent=2)+'\n')
    (OUT/'OUTPUT_SHA256SUMS.txt').write_text(''.join(f'{sha(p)}  {p.name}\n' for p in sorted(OUT.iterdir()) if p.is_file()))
    print(pd.DataFrame(desc).groupby('severity')[['qcv_mean', 'qcv_ceiling_frac', 'spearman_vs_s2']].mean().to_string())
    print(sm.to_string(index=False)); print(json.dumps(decision, indent=2)); print('D3_SEVERITY_COMPLETE', flush=True)

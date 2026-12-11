"""Paper A, experiment D1: five-seed replication of incremental pair-error
information (MCV vs M0) on the 15 configuration-target cells.

CPU only. Historical inputs are read-only and hash-checked. Writes one new
output directory and refuses to overwrite it. Follows the conventions of
FINAL_OFFLINE_COMPARISONS_V3 (same frozen inputs, same R03 SHA256-grouped
folds, same logistic specification, same SHA256-cluster bootstrap).

Run modes
  --gates-only   reconstruct features / LOW25 / baseline for seed 42 and stop
  (default)      full run; gates are always re-checked first

Pre-registered decision rule (fixed before any new-seed result is seen):
  For each new seed s in {43,44,45,46} and endpoint ALL:
    PASS_s if  >=4/5 configurations have negative point estimate
          and  the equal-configuration mean has a 95% bootstrap CI upper bound < 0.
  D1 REPLICATES if PASS_s holds for >=3 of the 4 new seeds.
  LOW25 is evaluated with the same rule as a secondary endpoint.
  Cell-level counts, REML/HK pooling and seed-to-seed spread are descriptive.
"""
from pathlib import Path
from itertools import combinations
import argparse, hashlib, json, warnings, platform, sys
import numpy as np
import pandas as pd
import sklearn, scipy
from scipy.special import softmax, xlogy
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.exceptions import ConvergenceWarning

# ---- paths and constants copied from FINAL_OFFLINE_COMPARISONS_V3 ----------
D = Path('${HOME}/FER_2026_ANALYSIS/day6_pairwise_risk_transfer')
W = D.parent/'PAPER_A_DERIVED_WORKSPACE/FIVE_SEED_EXTENSION_V1'
P = D/'PAPER_A_EVIDENCE_PACKAGE_V2'
P2 = D/'PAPER_A_DERIVED_WORKSPACE/R03_P2_BATCH_CLOSURE_20261115_01'
R03 = D/'PAPER_A_DERIVED_WORKSPACE/R03_FINAL_STAGE2D_SENSITIVITY_V2_20261129_01'
A = W/'QCV_FIVE_SEED_ASSEMBLED_V1'
CLEAN = W/'CLEAN_LOGIT_EXTENSION_V1/ALL60_CLEAN_SUMMARY_V2.json'
V3 = W/'FINAL_OFFLINE_COMPARISONS_V3'
OUT = W/'D1_FIVE_SEED_PAIR_ERROR_V1'
ROOT_MANIFEST_SHA = '3eecc29ea6211d9e68ea55c9a5095b26f308ffbec778e3271ca60a2ba327b1cd'
BASE = ['absolute_pair_margin','msp','entropy','top2_margin']
PAIRS = np.array(list(combinations(range(7),2)))
CLASSES = ['neutral','happy','sad','surprise','fear','disgust','angry']
CONFIG = {'D3FER_AffectNet':('D3FER','affectnet7'),'FERMam_AffectNet':('FERMam','affectnet7'),'FERMam_RAF':('FERMam','rafdb'),'POSTERPP_AffectNet':('POSTERv2','affectnet7'),'POSTERPP_RAF':('POSTERv2','rafdb')}
TARGET = {'rafdb':('RAF-DB','test',3068),'fer2013':('FER2013','val',3589),'expw':('ExpW','test',9091),'affectnet7':('AffectNet','val',3493)}
AFFECTED = {'D3FER_AffectNet__fer2013','D3FER_AffectNet__rafdb','FERMam_AffectNet__fer2013','FERMam_AffectNet__rafdb','FERMam_RAF__fer2013','POSTERPP_AffectNet__fer2013','POSTERPP_AffectNet__rafdb','POSTERPP_RAF__fer2013'}
SEEDS = list(range(42,47)); NEW_SEEDS = [43,44,45,46]
REPS = 10000
SEED = 20261210
FEATURE_TOL = 1e-5          # float32 logits -> derived features
REPRO_LL_TOL = 1e-4         # same comparability budget as V3 (documented amendment)
REPRO_MEAN_TOL = 1e-4
EPS = 1e-15
KEYS = ['image_id','pair_id']
ledger = {}

def require(x,msg):
    if not x: raise RuntimeError(msg)

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''): h.update(b)
    return h.hexdigest()

def readj(p): return json.loads(Path(p).read_text())

def check(p,expected=None):
    p=Path(p); actual=sha(p)
    require(expected is None or actual==expected, f'Hash mismatch: {p}')
    ledger[str(p)]=actual; return p

def sums(p):
    return {line.split(None,1)[1].lstrip('./'):line.split(None,1)[0] for line in p.read_text().splitlines() if line.strip() and len(line.split(None,1))==2 and len(line.split()[0])==64}

def archive(rel):
    require(rel in root_sums,f'Missing frozen manifest entry: {rel}')
    return check(P/rel,root_sums[rel])

def bools(s):
    a=s.astype(str).str.lower().map({'true':True,'false':False,'1':True,'0':False,'1.0':True,'0.0':False})
    require(a.notna().all(),'Invalid boolean field'); return a.to_numpy(bool)

def encoder():
    try: return OneHotEncoder(handle_unknown='error',sparse_output=False,dtype=np.float64)
    except TypeError: return OneHotEncoder(handle_unknown='error',sparse=False,dtype=np.float64)

def loss(y,p):
    p=np.clip(p,EPS,1-EPS); return -(y*np.log(p)+(1-y)*np.log1p(-p))

def fit(train,test,y):
    m=LogisticRegression(penalty='l2',C=1.,solver='lbfgs',class_weight=None,max_iter=5000)
    with warnings.catch_warnings():
        warnings.simplefilter('error',ConvergenceWarning); m.fit(train,y)
    return m.predict_proba(test)[:,1]

def predict(frame):
    """M0 and MCV out-of-fold predictions; identical specification to V3."""
    y=frame.pair_error.to_numpy(int); folds=frame.fold_analysis.to_numpy(int)
    out={'M0':np.full(len(y),np.nan),'MCV':np.full(len(y),np.nan)}
    for k in range(5):
        tr=folds!=k; te=~tr
        require(set(y[tr])=={0,1} and set(y[te])=={0,1},'Degenerate fold')
        sc=StandardScaler(); x=frame[BASE].to_numpy(float)
        xt=sc.fit_transform(x[tr]); xv=sc.transform(x[te]); enc=encoder()
        pair=frame[['pair_id']].astype(str)
        pt=enc.fit_transform(pair.loc[tr]); pv=enc.transform(pair.loc[te])
        require(pt.shape[1]==21,'Missing pair category')
        bt=np.column_stack([xt,pt]); bv=np.column_stack([xv,pv])
        out['M0'][te]=fit(bt,bv,y[tr])
        q=frame[['qcv']].to_numpy(float); sq=StandardScaler()
        out['MCV'][te]=fit(np.column_stack([bt,sq.fit_transform(q[tr])]),np.column_stack([bv,sq.transform(q[te])]),y[tr])
    require(all(np.isfinite(v).all() for v in out.values()),'Incomplete OOF')
    return out

# ---- candidate definitions, verified against frozen seed-42 columns --------
def feature_candidates(z,i,j):
    p=softmax(z,axis=1); ps=np.sort(p,axis=1); zs=np.sort(z,axis=1)
    m=z[i,PAIRS[j,0]]-z[i,PAIRS[j,1]]
    return {
      'absolute_pair_margin':{'abs_logit_margin':np.abs(m)},
      'msp':{'max_softmax':ps[:,-1][i]},
      'entropy':{'entropy_nats':(-xlogy(p,p).sum(1))[i],'entropy_bits':(-xlogy(p,p).sum(1)/np.log(2))[i],
                 'entropy_normalized':(-xlogy(p,p).sum(1)/np.log(7))[i]},
      'top2_margin':{'prob_top1_minus_top2':(ps[:,-1]-ps[:,-2])[i],'logit_top1_minus_top2':(zs[:,-1]-zs[:,-2])[i]},
    }, m

QMETHODS=['linear','lower','higher','nearest','midpoint','inverted_cdf','averaged_inverted_cdf',
          'closest_observation','interpolated_inverted_cdf','hazen','weibull','median_unbiased','normal_unbiased']

def low25_candidates(absm, pair_id, image_id):
    out={}; n=len(absm); order=np.argsort(absm,kind='mergesort')
    for name,k in [('floor',int(np.floor(.25*n))),('ceil',int(np.ceil(.25*n))),('round',int(np.round(.25*n)))]:
        r=np.zeros(n,bool); r[order[:k]]=True; out['cell_rank_'+name]=r
    for meth in QMETHODS:
        t=np.quantile(absm,.25,method=meth)
        out['cell_q25_'+meth+'_le']=absm<=t; out['cell_q25_'+meth+'_lt']=absm<t
    pr=pd.Series(absm).rank(method='average',pct=True).to_numpy()
    out['cell_pctrank_le']=pr<=.25
    for name,cmp in [('le',np.less_equal),('lt',np.less)]:
        g=pd.Series(absm).groupby(np.asarray(pair_id)).transform(lambda s:s.quantile(.25)).to_numpy()
        out['pair_q25_'+name]=cmp(absm,g)
    # per-image minimum margin, quartile over images
    img=pd.Series(absm).groupby(np.asarray(image_id)).transform('min').to_numpy()
    u=pd.Series(img).groupby(np.asarray(image_id)).first()
    out['image_min_q25_le']=img<=np.quantile(u,.25)
    return out

def resolve_rules(d,z,i,j):
    cands,_=feature_candidates(z,i,j); chosen={}; report={}
    for col,opts in cands.items():
        errs={k:float(np.max(np.abs(v-d[col].to_numpy(float)))) for k,v in opts.items()}
        report[col]=errs; ok=[k for k,e in errs.items() if e<=FEATURE_TOL]
        chosen[col]=ok[0] if ok else None
    lc=low25_candidates(d.absolute_pair_margin.to_numpy(float),d.pair_id,d.image_id)
    lrep={k:int((v!=d.low25.to_numpy(bool)).sum()) for k,v in lc.items()}
    report['low25']=lrep; report['low25_original_count']=int(d.low25.sum()); report['records']=int(len(d))
    chosen['low25']=[k for k,e in lrep.items() if e==0] or None
    return chosen,report

def build_seed_frame(ref,z,q,i,j,rules):
    d=ref[KEYS+['image_index','pair_index','true_class','sha256','fold_analysis']].copy()
    cands,m=feature_candidates(z,i,j)
    require(np.all(m!=0),'Exact clean tie in seed frame')
    for col in BASE: d[col]=cands[col][rules[col]]
    pred=np.where(m>0,PAIRS[j,0],PAIRS[j,1])
    d['pair_error']=(pred!=d.true_class.to_numpy()).astype(int)
    d['low25']=low25_candidates(d.absolute_pair_margin.to_numpy(float),d.pair_id,d.image_id)[rules['low25']]
    d['qcv']=q['qcv'][i,j].astype(float)
    require(np.isfinite(d[BASE+['qcv']].to_numpy(float)).all(),'Nonfinite seed features')
    return d

def load_reference(config,target):
    """Seed-42 label-grounded records with R03 folds (logic copied from V3 load_cell)."""
    stem=f'{config}__{target}'; model,source=CONFIG[config]; dataset,split,n=TARGET[target]
    pr='01_primary_evidence/02_label_grounded_pair_records/stage2b_label_grounded/'
    oo='01_primary_evidence/03_oof_incremental_prediction/stage2c_oof_m0_vs_mcv/'
    d=pd.read_csv(archive(pr+stem+'_label_grounded_pairs.csv.gz'))
    o=pd.read_csv(archive(oo+stem+'_oof_predictions.csv.gz'))
    require(len(d)==len(o)==n*6 and not d.duplicated(KEYS).any() and not o.duplicated(KEYS).any(),stem+' row/key mismatch')
    o=o.set_index(KEYS).reindex(pd.MultiIndex.from_frame(d[KEYS])).reset_index()
    for col in ['path','fold','pair_error','pair_index','image_index']:
        require(np.array_equal(d[col].to_numpy(),o[col].to_numpy()),stem+' original mismatch: '+col)
    d['low25']=bools(d.low25); d['fold_analysis']=d['fold'].astype(int)
    d['p0_saved']=o.p_error_m0_oof; d['p1_saved']=o.p_error_mcv_oof
    h=hm[(hm.dataset==dataset)&(hm.split==split)&(hm.split_role.str.lower()=='eval')].copy()
    h['basename']=h.absolute_path.map(lambda p:Path(p).name)
    require(h.basename.is_unique and h.sha256.notna().all(),stem+' invalid SHA manifest')
    d['sha256']=d.path.map(lambda p:Path(p).name).map(h.set_index('basename').sha256)
    require(d.sha256.notna().all(),stem+' SHA join incomplete')
    if stem in AFFECTED:
        rel='stage2c_corrected_oof/'+stem+'_sha256_grouped_oof.csv.gz'
        require(rel in p2_sums,stem+' absent P2 checksum')
        c=pd.read_csv(check(P2/rel,p2_sums[rel]))
        c=c.set_index(KEYS).reindex(pd.MultiIndex.from_frame(d[KEYS])).reset_index()
        for col in ['path','sha256','pair_error','fold','pair_index']:
            require(np.array_equal(c[col].to_numpy(),d[col].to_numpy()),stem+' P2 mismatch '+col)
        d['fold_analysis']=c.fold_corrected.astype(int)
        d['p0_saved']=c.p_error_m0_sha256_grouped_oof; d['p1_saved']=c.p_error_mcv_sha256_grouped_oof
    require(set(d.fold_analysis)==set(range(5)) and d.groupby('sha256').fold_analysis.nunique().max()==1 and d.groupby('image_id').fold_analysis.nunique().max()==1,stem+' cross-fold leakage')
    i=d.image_index.to_numpy(int); j=d.pair_index.to_numpy(int)
    require(np.array_equal(PAIRS[j],d[['class_a','class_b']].to_numpy(int)),stem+' pair index mismatch')
    return d,i,j,model,source,n

def seed_inputs(config,target,seed,d,i,j,model,source,n):
    rec=assembly[(config,seed,target)]
    ident=pd.read_csv(check(rec['identity'],rec['identity_sha256']),dtype={'image_id':str,'path':str})
    require(len(ident)==n and np.array_equal(ident.path.to_numpy()[i],d.path.astype(str).to_numpy()),f'{config}/{target}/{seed} identity mismatch')
    if seed==42:
        directory=D.parent/'day4_ccdea/embeddings'/model/('train_'+source)/('eval_'+target)
        for fn in ['logits.npy','sample_metrics.csv','run_metadata.json']: check(directory/fn)
    else:
        cr=clean_cells[(config,seed,target)]; directory=Path(cr['directory'])
        require(cr['task']['checkpoint_sha256']==rec['checkpoint_sha256'],'checkpoint mismatch')
        for fn in ['logits.npy','sample_metrics.csv','run_metadata.json']:
            p=directory/fn; require(str(p) in clean_hashes,'unregistered clean input'); check(p,clean_hashes[str(p)])
    md=readj(directory/'run_metadata.json')
    require(md['checkpoint_sha256']==rec['checkpoint_sha256'] and md['canonical_classes']==CLASSES and md['train_domain']==source and md['eval_domain']==target,'clean metadata mismatch')
    z=np.load(directory/'logits.npy',allow_pickle=False).astype(float)
    m=pd.read_csv(directory/'sample_metrics.csv')
    require(z.shape==(n,7) and np.isfinite(z).all() and np.array_equal(m.path.astype(str),ident.path),'clean data mismatch')
    require(np.array_equal(m.label.to_numpy()[i],d.true_class.to_numpy()),'label mismatch')
    q=dict(np.load(check(rec['npz'],rec['npz_sha256']),allow_pickle=False))
    margin=z[:,PAIRS[:,0]]-z[:,PAIRS[:,1]]
    require(np.array_equal(margin.astype(np.float32),q['clean_pair_margin']),'clean margin / qCV anchor mismatch (same-checkpoint rule)')
    return z,q

def cell_bootstrap(d,pred,rng):
    y=d.pair_error.to_numpy(int); delta=loss(y,pred['MCV'])-loss(y,pred['M0'])
    groups,gi=np.unique(d.sha256.to_numpy(str),return_inverse=True); ng=len(groups)
    out={}; boots=np.empty((REPS,2))
    masks=[np.ones(len(y),bool),d.low25.to_numpy(bool)]
    nums=[np.bincount(gi[mk],weights=delta[mk],minlength=ng) for mk in masks]
    dens=[np.bincount(gi[mk],minlength=ng) for mk in masks]
    for st in range(0,REPS,50):
        en=min(REPS,st+50); w=rng.multinomial(ng,np.full(ng,1/ng),size=en-st).astype(float)
        for e in range(2):
            den=w@dens[e]; require(np.all(den>0),'Empty bootstrap endpoint'); boots[st:en,e]=(w@nums[e])/den
    for e,ep in enumerate(['ALL','LOW25']):
        out[ep]=float(delta[masks[e]].mean())
    return out,boots

def reml_hk(y,v):
    """REML tau^2 (Fisher scoring) + Hartung-Knapp CI and t-based PI. Descriptive."""
    y=np.asarray(y,float); v=np.asarray(v,float); k=len(y); tau2=max(0.,np.var(y,ddof=1)-v.mean())
    for _ in range(500):
        w=1/(v+tau2); mu=np.sum(w*y)/w.sum()
        new=max(0.,np.sum(w**2*((y-mu)**2-v))/np.sum(w**2)+1/w.sum())
        if abs(new-tau2)<1e-14: tau2=new; break
        tau2=new
    w=1/(v+tau2); mu=np.sum(w*y)/w.sum()
    se=np.sqrt(np.sum(w*(y-mu)**2)/((k-1)*w.sum())); t=stats.t.ppf(.975,k-1)
    pi=stats.t.ppf(.975,k-2)*np.sqrt(tau2+se**2)
    Q=np.sum((y-mu)**2/v); I2=max(0.,(Q-(k-1))/Q)*100 if Q>0 else 0.
    return dict(mu=mu,ci_low=mu-t*se,ci_high=mu+t*se,pi_low=mu-pi,pi_high=mu+pi,tau2=tau2,I2=I2)

if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--gates-only',action='store_true'); args=ap.parse_args()
    require(not OUT.exists(),f'Refusing existing output: {OUT}')
    root_sums=sums(check(P/'00_manifest/ROOT_FILE_MANIFEST_SHA256_V2.txt',ROOT_MANIFEST_SHA))
    p2_sums=sums(check(P2/'OUTPUT_SHA256SUMS.txt'))
    hm=pd.read_csv(archive('03_provenance/dataset_integrity/cross_dataset/cross_dataset_perceptual_hash_manifest.csv'),low_memory=False)
    asm=readj(check(A/'ALL75_QCV_ASSEMBLY_SUMMARY_V1.json'))
    require(asm['status']=='ALL75_QCV_MATRICES_VERIFIED' and len(asm['results'])==75,'Assembly incomplete')
    assembly={(r['config'],int(r['seed']),r['target']):r for r in asm['results']}
    clean=readj(check(CLEAN,asm['clean_summary_sha256']))
    require(clean['status']=='ALL60_CLEAN_LOGIT_CELLS_VERIFIED','Clean summary incomplete')
    clean_cells={(r['task']['config'],int(r['task']['seed']),r['task']['target']):r for r in clean['cells']}
    clean_hashes={r['path']:r['sha256'] for g in clean['results'] for r in g['artifacts']}
    cells=[(c,t) for c,(_,s) in CONFIG.items() for t in TARGET if t!=s]
    require(len(cells)==15,'Population mismatch')

    # ---------------- Gates on seed 42 (no new-seed data touched) ----------------
    gate_rows=[]; refs={}; feat_rules=[]; low_sets=[]; loaded={}; reports={}
    for c,t in cells:                       # pass 1: identify one rule set valid in all 15 cells
        stem=f'{c}__{t}'; d,i,j,model,source,n=load_reference(c,t)
        z,q=seed_inputs(c,t,42,d,i,j,model,source,n)
        require(np.allclose(q['qcv'][i,j],d.qcv,rtol=0,atol=1e-7),stem+' historical qCV mismatch')
        rules,report=resolve_rules(d,z,i,j); reports[stem]=report
        print(f'GATE {stem}: features={ {k:v for k,v in rules.items() if k!="low25"} } low25_matches={rules["low25"]} '
              f'(original n_low={report["low25_original_count"]} of {report["records"]})',flush=True)
        if any(v is None for v in rules.values()):
            print(json.dumps(report,indent=1)); raise RuntimeError(stem+' feature/LOW25 rule not identified; send this report back. No models fitted.')
        feat_rules.append(json.dumps({k:v for k,v in rules.items() if k!='low25'},sort_keys=True)); low_sets.append(set(rules['low25']))
        loaded[stem]=(d,i,j,model,source,n,z,q)
    require(len(set(feat_rules))==1,'Feature rules differ across cells')
    common=set.intersection(*low_sets)
    if not common:
        print(json.dumps({k:v['low25'] for k,v in reports.items()},indent=1))
        raise RuntimeError('No single LOW25 rule reproduces all 15 cells; send this report back. No models fitted.')
    pref=['cell_rank_floor','cell_rank_round','cell_rank_ceil','cell_q25_linear_le']
    low_rule=next((r for r in pref if r in common),sorted(common)[0])
    rules=dict(json.loads(feat_rules[0]),low25=low_rule); rules_all=[json.dumps(rules,sort_keys=True)]
    print(f'LOW25 rules valid in all 15 cells: {sorted(common)}; using {low_rule}',flush=True)
    for c,t in cells:                       # pass 2: seed-42 refit vs saved R03 predictions
        stem=f'{c}__{t}'; d,i,j,model,source,n,z,q=loaded[stem]
        f42=build_seed_frame(d,z,q,i,j,rules)
        require(np.array_equal(f42.pair_error.to_numpy(),d.pair_error.to_numpy()) and np.array_equal(f42.low25.to_numpy(),d.low25.to_numpy()),stem+' seed-42 endpoint/LOW25 rebuild mismatch')
        b=predict(f42); y=f42.pair_error.to_numpy(int); row={'cell':stem}
        ok=True
        for name,col in [('M0','p0_saved'),('MCV','p1_saved')]:
            e=np.abs(b[name]-d[col].to_numpy(float)); row[name+'_mean_abs_error']=float(e.mean()); ok&=e.mean()<=REPRO_MEAN_TOL
        for ep,mk in [('ALL',np.ones(len(y),bool)),('LOW25',f42.low25.to_numpy(bool))]:
            old=loss(y[mk],d.p1_saved.to_numpy(float)[mk]).mean()-loss(y[mk],d.p0_saved.to_numpy(float)[mk]).mean()
            new=loss(y[mk],b['MCV'][mk]).mean()-loss(y[mk],b['M0'][mk]).mean()
            row[ep+'_contrast_discrepancy']=float(new-old); ok&=abs(new-old)<=REPRO_LL_TOL
        row['pass']=bool(ok); gate_rows.append(row); refs[stem]=(d,i,j,model,source,n,rules)
        print(f'REFIT {stem}: {"PASS" if ok else "REVIEW"}',flush=True)
    require(all(r['pass'] for r in gate_rows),'Seed-42 baseline reconstruction outside V3 budget. No new seeds fitted.\n'+pd.DataFrame(gate_rows).to_string())
    print('ALL15_SEED42_GATES_PASS',flush=True)
    if args.gates_only:
        print(pd.DataFrame(gate_rows).to_string()); print('RULES',rules_all[0]); sys.exit(0)

    OUT.mkdir(exist_ok=False)
    protocol={'experiment':'D1 five-seed replication of MCV vs M0','decision_rule':__doc__.split('Pre-registered decision rule')[1].strip(),
              'rules':json.loads(rules_all[0]),'folds':'R03 SHA256-grouped folds reused for every seed','endpoint':'per-seed clean pair error on label-grounded pairs',
              'bootstrap_reps':REPS,'bootstrap_seed':SEED,'cluster':'SHA256','config_estimand':'equal-target mean of record-weighted cell means',
              'script_sha256':sha(Path(__file__)),'python':platform.python_version(),'sklearn':sklearn.__version__,'numpy':np.__version__,'scipy':scipy.__version__,'pandas':pd.__version__}
    (OUT/'PROTOCOL_D1_V1.json').write_text(json.dumps(protocol,indent=2)+'\n')
    pd.DataFrame(gate_rows).to_csv(OUT/'SEED42_GATES_D1_V1.csv',index=False)

    cellrows=[]; boot={}
    for si,seed in enumerate(SEEDS):
        for k,(c,t) in enumerate(cells):
            stem=f'{c}__{t}'; d,i,j,model,source,n,rules=refs[stem]
            z,q=seed_inputs(c,t,seed,d,i,j,model,source,n)
            f=build_seed_frame(d,z,q,i,j,rules)
            pred=predict(f)
            est,bs=cell_bootstrap(f,pred,np.random.default_rng(np.random.SeedSequence([SEED,seed,k])))
            boot[(seed,stem)]=bs
            for e,ep in enumerate(['ALL','LOW25']):
                lo,hi=np.quantile(bs[:,e],[.025,.975])
                cellrows.append({'seed':seed,'config':c,'target':t,'endpoint':ep,'records':int(len(f) if ep=='ALL' else f.low25.sum()),
                                 'error_rate':float(f.pair_error.mean()),'delta_LL':est[ep],'ci_low':float(lo),'ci_high':float(hi),
                                 'relative_LL_pct':float(100*est[ep]/loss(f.pair_error.to_numpy(int)[(np.ones(len(f),bool) if ep=='ALL' else f.low25.to_numpy(bool))],pred['M0'][(np.ones(len(f),bool) if ep=='ALL' else f.low25.to_numpy(bool))]).mean())})
            print(f'SEED {seed} CELL {stem} ALL {est["ALL"]:+.6f} LOW25 {est["LOW25"]:+.6f}',flush=True)
    cr=pd.DataFrame(cellrows); require(len(cr)==150,'Incomplete cell population'); cr.to_csv(OUT/'CELL_RESULTS_D1_V1.csv',index=False)

    confrows=[]; poolrows=[]; decision={}
    for seed in SEEDS:
        for e,ep in enumerate(['ALL','LOW25']):
            cfg_boot={}
            for c in CONFIG:
                stems=[f'{c}__{t}' for cc,t in cells if cc==c]
                arr=np.mean([boot[(seed,s)][:,e] for s in stems],axis=0); cfg_boot[c]=arr
                est=float(cr[(cr.seed==seed)&(cr.config==c)&(cr.endpoint==ep)].delta_LL.mean())
                lo,hi=np.quantile(arr,[.025,.975])
                confrows.append({'seed':seed,'config':c,'endpoint':ep,'delta_LL':est,'ci_low':float(lo),'ci_high':float(hi),'boot_var':float(arr.var(ddof=1))})
            sub=pd.DataFrame([r for r in confrows if r['seed']==seed and r['endpoint']==ep])
            eq=np.mean(list(cfg_boot.values()),axis=0); lo,hi=np.quantile(eq,[.025,.975])
            rm=reml_hk(sub.delta_LL,sub.boot_var)
            npos=int((sub.delta_LL<0).sum()); passed=bool(npos>=4 and hi<0)
            poolrows.append({'seed':seed,'endpoint':ep,'configs_negative':npos,'configs_ci_below_zero':int((sub.ci_high<0).sum()),
                             'cells_negative':int((cr[(cr.seed==seed)&(cr.endpoint==ep)].delta_LL<0).sum()),
                             'equal_config_mean':float(sub.delta_LL.mean()),'eq_ci_low':float(lo),'eq_ci_high':float(hi),
                             **{'reml_'+k:float(v) for k,v in rm.items()},'PASS':passed})
    cf=pd.DataFrame(confrows); cf.to_csv(OUT/'CONFIG_RESULTS_D1_V1.csv',index=False)
    pl=pd.DataFrame(poolrows); pl.to_csv(OUT/'SEED_SUMMARY_D1_V1.csv',index=False)
    for ep in ['ALL','LOW25']:
        k=int(pl[(pl.endpoint==ep)&(pl.seed.isin(NEW_SEEDS))].PASS.sum())
        decision[ep]={'new_seeds_passing':k,'of':4,'REPLICATES':k>=3}
    s42=pl[(pl.seed==42)&(pl.endpoint=='ALL')].iloc[0]
    decision['seed42_reml_vs_R03_record']={'reml_mu':float(s42.reml_mu),'R03_recorded_mu':-0.003641,'note':'descriptive check of pooling implementation; not a gate'}
    (OUT/'DECISION_D1_V1.json').write_text(json.dumps(decision,indent=2)+'\n')
    np.savez_compressed(OUT/'BOOTSTRAP_D1_V1.npz',**{f'{s}__{st}':v for (s,st),v in boot.items()})
    (OUT/'INPUT_HASH_LEDGER_D1_V1.json').write_text(json.dumps(ledger,indent=2)+'\n')
    (OUT/'OUTPUT_SHA256SUMS.txt').write_text(''.join(f'{sha(p)}  {p.name}\n' for p in sorted(OUT.iterdir()) if p.is_file()))
    print(pl.to_string(index=False)); print(json.dumps(decision,indent=2))
    print('D1_FIVE_SEED_COMPLETE',flush=True)

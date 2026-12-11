"""Paper A, reviewer actions 11, 13, 14. CPU only; historical inputs read-only."""
from pathlib import Path
from itertools import combinations
import hashlib, json, warnings, platform
import numpy as np
import pandas as pd
import sklearn
from scipy.special import softmax, expit, xlogy
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import roc_auc_score, average_precision_score

D = Path('${HOME}/FER_2026_ANALYSIS/day6_pairwise_risk_transfer')
W = D.parent/'PAPER_A_DERIVED_WORKSPACE/FIVE_SEED_EXTENSION_V1'
P = D/'PAPER_A_EVIDENCE_PACKAGE_V2'
P2 = D/'PAPER_A_DERIVED_WORKSPACE/R03_P2_BATCH_CLOSURE_20261115_01'
R03 = D/'PAPER_A_DERIVED_WORKSPACE/R03_FINAL_STAGE2D_SENSITIVITY_V2_20261129_01'
A = W/'QCV_FIVE_SEED_ASSEMBLED_V1'
CLEAN = W/'CLEAN_LOGIT_EXTENSION_V1/ALL60_CLEAN_SUMMARY_V2.json'
OUT = W/'FINAL_OFFLINE_COMPARISONS_V3'
BASE = ['absolute_pair_margin','msp','entropy','top2_margin']
ENS = ['ensemble_entropy','member_entropy_mean','ensemble_mi','variation_ratio','pair_margin_sd','pair_opposition']
FAMILIES = ['q_blur','q_noise_mean16','q_brightness','q_jpeg','q_occlusion_mean16']
SHORT = ['blur','noise','brightness','jpeg','occlusion']
PAIRS = np.array(list(combinations(range(7),2)))
CLASSES = ['neutral','happy','sad','surprise','fear','disgust','angry']
CONFIG = {'D3FER_AffectNet':('D3FER','affectnet7'),'FERMam_AffectNet':('FERMam','affectnet7'),'FERMam_RAF':('FERMam','rafdb'),'POSTERPP_AffectNet':('POSTERv2','affectnet7'),'POSTERPP_RAF':('POSTERv2','rafdb')}
TARGET = {'rafdb':('RAF-DB','test',3068),'fer2013':('FER2013','val',3589),'expw':('ExpW','test',9091),'affectnet7':('AffectNet','val',3493)}
AFFECTED = {'D3FER_AffectNet__fer2013','D3FER_AffectNet__rafdb','FERMam_AffectNet__fer2013','FERMam_AffectNet__rafdb','FERMam_RAF__fer2013','POSTERPP_AffectNet__fer2013','POSTERPP_AffectNet__rafdb','POSTERPP_RAF__fer2013'}
SEEDS = list(range(42,47))
REPS = 10000
SEED = 20261208
REPRO_LL_TOL = 1e-4
REPRO_MEAN_TOL = 1e-4
EPS = 1e-15
METRIC_EPS = 1e-12
KEYS = ['image_id','pair_id']
SPECS = {'M0':[], 'MCV':['qcv'], 'MENS':ENS, 'MENS_CV':ENS+['qcv']}
for f in SHORT:
    SPECS['MCV_without_'+f] = ['without_'+f]
    SPECS['MENS_CV_without_'+f] = ENS+['without_'+f]
CONTRASTS = [('MCV','M0'),('MENS','M0'),('MENS_CV','MENS'),('MENS_CV','MCV')]
for f in SHORT:
    CONTRASTS += [('MCV_without_'+f,'M0'),('MENS_CV_without_'+f,'MENS'),('MCV_without_'+f,'MCV'),('MENS_CV_without_'+f,'MENS_CV')]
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
    ledger[str(p)] = actual
    return p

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

def predict(frame, names):
    y=frame.pair_error.to_numpy(int); folds=frame.fold_analysis.to_numpy(int)
    result={name:np.full(len(y),np.nan) for name in names}
    for k in range(5):
        tr=folds!=k; te=~tr
        require(set(y[tr])=={0,1} and set(y[te])=={0,1},'Degenerate fold')
        sc=StandardScaler(); x=frame[BASE].to_numpy(float)
        xt=sc.fit_transform(x[tr]); xv=sc.transform(x[te]); enc=encoder()
        pair=frame[['pair_id']].astype(str)
        pt=enc.fit_transform(pair.loc[tr]); pv=enc.transform(pair.loc[te])
        require(pt.shape[1]==21,'Missing pair category')
        bt=np.column_stack([xt,pt]); bv=np.column_stack([xv,pv])
        extra={}
        for col in set(c for name in names for c in SPECS[name]):
            a=frame[[col]].to_numpy(float); sc=StandardScaler(); extra[col]=(sc.fit_transform(a[tr]),sc.transform(a[te]))
        for name in names:
            cols=SPECS[name]
            t=np.column_stack([bt]+[extra[c][0] for c in cols]); v=np.column_stack([bv]+[extra[c][1] for c in cols])
            result[name][te]=fit(t,v,y[tr])
    require(all(np.isfinite(v).all() for v in result.values()),'Incomplete OOF')
    return result

def load_cell(config,target):
    stem=f'{config}__{target}'; model,source=CONFIG[config]; dataset,split,n=TARGET[target]
    pr='01_primary_evidence/02_label_grounded_pair_records/stage2b_label_grounded/'
    oo='01_primary_evidence/03_oof_incremental_prediction/stage2c_oof_m0_vs_mcv/'
    d=pd.read_csv(archive(pr+stem+'_label_grounded_pairs.csv.gz'))
    o=pd.read_csv(archive(oo+stem+'_oof_predictions.csv.gz'))
    require(len(d)==len(o)==n*6 and not d.duplicated(KEYS).any() and not o.duplicated(KEYS).any(),stem+' row/key mismatch')
    o=o.set_index(KEYS).reindex(pd.MultiIndex.from_frame(d[KEYS])).reset_index()
    for col in ['path','fold','pair_error','pair_index','image_index']:
        require(np.array_equal(d[col].to_numpy(),o[col].to_numpy()),stem+' original mismatch: '+col)
    for col in ['qcv']+BASE:
        require(np.allclose(d[col],o[col],rtol=1e-12,atol=1e-12),stem+' original numeric mismatch: '+col)
    require(np.array_equal(bools(d.low25),bools(o.low25)),stem+' LOW25 mismatch')
    d['low25']=bools(d.low25)
    d['fold_analysis']=d['fold'].astype(int)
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
        require(len(c)==len(d) and not c.duplicated(KEYS).any(),stem+' invalid P2 population')
        c=c.set_index(KEYS).reindex(pd.MultiIndex.from_frame(d[KEYS])).reset_index()
        for col in ['path','sha256','pair_error','fold','pair_index']:
            require(np.array_equal(c[col].to_numpy(),d[col].to_numpy()),stem+' P2 mismatch '+col)
        require(np.array_equal(bools(c.low25),d.low25.to_numpy()),stem+' P2 LOW25 mismatch')
        for col in BASE+['qcv']:
            require(np.allclose(c[col],d[col],rtol=0,atol=1e-12),stem+' P2 feature mismatch '+col)
        require(np.array_equal(c.fold_original,d.fold),stem+' original fold mismatch')
        require(np.max(np.abs(c.p_error_m0_original_saved_oof-d.p0_saved))<=1e-14 and np.max(np.abs(c.p_error_mcv_original_saved_oof-d.p1_saved))<=1e-14,stem+' saved predictions mismatch')
        d['fold_analysis']=c.fold_corrected.astype(int); d['p0_saved']=c.p_error_m0_sha256_grouped_oof; d['p1_saved']=c.p_error_mcv_sha256_grouped_oof
    require(set(d.fold_analysis)==set(range(5)) and d.groupby('sha256').fold_analysis.nunique().max()==1 and d.groupby('image_id').fold_analysis.nunique().max()==1,stem+' cross-fold leakage')
    require(d.groupby('image_id').size().eq(6).all(),stem+' six-pair endpoint mismatch')
    require(np.isin(d.pair_error,[0,1]).all(),stem+' invalid endpoint')
    i=d.image_index.to_numpy(int); j=d.pair_index.to_numpy(int)
    require(np.all((i>=0)&(i<n)) and np.all((j>=0)&(j<21)),stem+' index range')
    require(np.array_equal(PAIRS[j],d[['class_a','class_b']].to_numpy(int)),stem+' pair index mismatch')
    require(np.isin(d.true_class,range(7)).all() and np.all((d.true_class==d.class_a)|(d.true_class==d.class_b)),stem+' invalid grounded pair')
    logits=[]; ref=None; fam=None
    for seed in SEEDS:
        rec=assembly[(config,seed,target)]
        ident=pd.read_csv(check(rec['identity'],rec['identity_sha256']),dtype={'image_id':str,'path':str})
        require(len(ident)==n and np.array_equal(ident.image_index,np.arange(n)),stem+' identity index')
        require(np.array_equal(ident.path.to_numpy()[i],d.path.astype(str).to_numpy()) and np.array_equal(ident.image_id.to_numpy()[i],d.image_id.astype(str).to_numpy()),stem+' identity mismatch')
        if ref is None: ref=ident
        else: require(ref.equals(ident),stem+' cross-seed identity mismatch')
        if seed==42:
            directory=D.parent/'day4_ccdea/embeddings'/model/('train_'+source)/('eval_'+target)
            check(directory/'logits.npy'); check(directory/'sample_metrics.csv'); check(directory/'run_metadata.json')
        else:
            cr=clean_cells[(config,seed,target)]; directory=Path(cr['directory'])
            require(cr['task']['checkpoint_sha256']==rec['checkpoint_sha256'],stem+' checkpoint mismatch')
            for fn in ['logits.npy','sample_metrics.csv','run_metadata.json']:
                p=directory/fn; require(str(p) in clean_hashes,stem+' unregistered clean input'); check(p,clean_hashes[str(p)])
        md=readj(directory/'run_metadata.json')
        require(md['checkpoint_sha256']==rec['checkpoint_sha256'] and md['canonical_classes']==CLASSES and md['train_domain']==source and md['eval_domain']==target,stem+' clean metadata mismatch')
        z=np.load(directory/'logits.npy',allow_pickle=False).astype(float)
        m=pd.read_csv(directory/'sample_metrics.csv')
        require(z.shape==(n,7) and np.isfinite(z).all() and np.array_equal(m.path.astype(str),ident.path),stem+' clean data mismatch')
        require(np.array_equal(m.label.to_numpy()[i],d.true_class.to_numpy()),stem+' label mismatch')
        with np.load(check(rec['npz'],rec['npz_sha256']),allow_pickle=False) as q:
            margin=z[:,PAIRS[:,0]]-z[:,PAIRS[:,1]]
            require(np.array_equal(margin.astype(np.float32),q['clean_pair_margin']),stem+' clean margin mismatch')
            if seed==42:
                require(np.allclose(q['qcv'][i,j],d.qcv,rtol=0,atol=1e-7),stem+' historical qCV mismatch')
                require(np.allclose(margin[i,j],d.clean_pair_margin,rtol=1e-6,atol=1e-6),stem+' historical margin mismatch')
                pred=np.where(margin[i,j]>0,PAIRS[j,0],PAIRS[j,1]); require(np.array_equal(pred,d.pair_prediction) and np.array_equal((pred!=d.true_class).astype(int),d.pair_error),stem+' endpoint reconstruction mismatch')
                fam=np.stack([q[f][i,j].astype(float) for f in FAMILIES],axis=1)
        logits.append(z)
    z=np.stack(logits); p=softmax(z,axis=2); pbar=p.mean(axis=0)
    hbar=-xlogy(pbar,pbar).sum(axis=1); hmemb=-xlogy(p,p).sum(axis=2).mean(axis=0)
    votes=np.argmax(z,axis=2); vr=1-max_votes(votes)/5.
    margins=z[:,i,PAIRS[j,0]]-z[:,i,PAIRS[j,1]]
    d['ensemble_entropy']=hbar[i]; d['member_entropy_mean']=hmemb[i]; d['ensemble_mi']=np.maximum(0,hbar-hmemb)[i]; d['variation_ratio']=vr[i]
    d['pair_margin_sd']=margins.std(axis=0,ddof=1)
    d['pair_opposition']=expit(-np.sign(margins[0])[None,:]*margins).mean(axis=0)
    for k,f in enumerate(SHORT): d['without_'+f]=np.delete(fam,k,axis=1).mean(axis=1)
    require(np.isfinite(d[BASE+ENS+['qcv']+['without_'+f for f in SHORT]+['p0_saved','p1_saved']].to_numpy(float)).all(),stem+' nonfinite input')
    return d

def max_votes(v): return np.stack([(v==k).sum(axis=0) for k in range(7)]).max(axis=0)

def metrics(y,p):
    nll=float(loss(y,p).mean()); p=np.clip(p,METRIC_EPS,1-METRIC_EPS); order=np.argsort(p,kind='mergesort'); yy=y[order]; n=len(y)
    out={'NLL':nll,'Brier':float(np.mean((p-y)**2)),'AUROC':float(roc_auc_score(y,p)),'AUPRC':float(average_precision_score(y,p)), 'adaptive_ECE_15bin':float(sum(len(ix)/n*abs(p[ix].mean()-y[ix].mean()) for ix in np.array_split(order,15) if len(ix))), 'AURC':float(np.mean(np.cumsum(yy)/np.arange(1,n+1)))}
    for c in [.5,.8,.9]: out[f'risk_at_{int(c*100)}pct_coverage']=float(yy[:max(1,int(c*n))].mean())
    return out

def bootstrap(d,pred,rng):
    y=d.pair_error.to_numpy(int); low=d.low25.to_numpy(bool)
    groups,gi=np.unique(d.sha256.to_numpy(str),return_inverse=True); ng=len(groups)
    ll={k:loss(y,p) for k,p in pred.items()}
    delta=np.column_stack([ll[a]-ll[b] for a,b in CONTRASTS]); results=[]; arrays={}
    # Shared SHA resampling weights across contrasts and endpoints; bounded batches.
    nums=[]; dens=[]
    for mask in [np.ones(len(y),bool),low]:
        nums.append(np.stack([np.bincount(gi[mask],weights=delta[mask,k],minlength=ng) for k in range(len(CONTRASTS))],axis=1))
        dens.append(np.bincount(gi[mask],minlength=ng))
    boot=np.empty((REPS,2,len(CONTRASTS)))
    for st in range(0,REPS,50):
        en=min(REPS,st+50); w=rng.multinomial(ng,np.full(ng,1/ng),size=en-st).astype(float)
        for e in range(2):
            den=w@dens[e]; require(np.all(den>0),'Empty bootstrap endpoint'); boot[st:en,e,:]=(w@nums[e])/den[:,None]
    for e,endpoint in enumerate(['ALL','LOW25']):
        mask=np.ones(len(y),bool) if e==0 else low
        for k,(a,b) in enumerate(CONTRASTS):
            lo,hi=np.quantile(boot[:,e,k],[.025,.975]); results.append({'endpoint':endpoint,'treatment':a,'comparator':b,'records':int(mask.sum()),'delta_LL':float(delta[mask,k].mean()),'ci_low':float(lo),'ci_high':float(hi)})
    return results,boot

if __name__=='__main__':
    require(not OUT.exists(),f'Refusing existing output: {OUT}')
    root_manifest=check(P/'00_manifest/ROOT_FILE_MANIFEST_SHA256_V2.txt','3eecc29ea6211d9e68ea55c9a5095b26f308ffbec778e3271ca60a2ba327b1cd')
    root_sums=sums(root_manifest); p2_sums=sums(check(P2/'OUTPUT_SHA256SUMS.txt'))
    hm=pd.read_csv(archive('03_provenance/dataset_integrity/cross_dataset/cross_dataset_perceptual_hash_manifest.csv'),low_memory=False)
    asm=readj(check(A/'ALL75_QCV_ASSEMBLY_SUMMARY_V1.json'))
    require(asm['status']=='ALL75_QCV_MATRICES_VERIFIED' and len(asm['results'])==75,'Assembly incomplete')
    assembly={(r['config'],int(r['seed']),r['target']):r for r in asm['results']}
    require(len(assembly)==75,'Duplicate assembly entries')
    clean=readj(check(CLEAN,asm['clean_summary_sha256']))
    require(clean['status']=='ALL60_CLEAN_LOGIT_CELLS_VERIFIED','Clean summary incomplete')
    clean_cells={(r['task']['config'],int(r['task']['seed']),r['task']['target']):r for r in clean['cells']}
    clean_hashes={r['path']:r['sha256'] for g in clean['results'] for r in g['artifacts']}
    require(len(clean_cells)==60 and len(clean_hashes)==180,'Clean population mismatch')
    r03audit=pd.read_csv(check(R03/'FULL_15_CELL_SHA256_FOLD_AUDIT.csv'))
    require(len(r03audit)==15 and r03audit.cross_fold_sha_groups_analysis.eq(0).all(),'R03 fold audit mismatch')
    cells=[(c,t) for c,(_,s) in CONFIG.items() for t in TARGET if t!=s]
    require(len(cells)==15 and len(AFFECTED)==8,'Population mismatch')
    OUT.mkdir(exist_ok=False)
    protocol={'specs':SPECS,'contrasts':CONTRASTS,'baseline':BASE+['pair_id'],'C':1.0,'max_iter':5000,'reference_seed':42,'ensemble_seeds':SEEDS,'folds':5,'endpoint':'reference pair_error','low25':'unchanged','primary_contrast':['MENS_CV','MENS'],'primary_endpoint':'ALL; LOW25 secondary','bootstrap_reps':REPS,'bootstrap_seed':SEED,'bootstrap_cluster':'SHA256','interval':'pointwise percentile conditional on fitted OOF models','reconstruction_mean_probability_tolerance':REPRO_MEAN_TOL,'reconstruction_endpoint_LL_tolerance':REPRO_LL_TOL,'reconstruction_contrast_LL_tolerance':REPRO_LL_TOL,'reconstruction_max_probability':'reported, not a gate','amendment':'V1/V2 stopped before new fits. V3 compares matched refits only; frozen saved predictions are separate historical anchors. All 15 reconstruction audits are retained before adjudication. Endpoint tolerance 0.0001 nats is an absolute numerical comparability budget, not an efficacy threshold.','metric_epsilon':METRIC_EPS,'fit_loss_epsilon':EPS,'ece_bins':15,'family_weights':'equal among retained families','script_sha256':sha(Path(__file__)),'python':platform.python_version(),'sklearn':sklearn.__version__,'numpy':np.__version__,'pandas':pd.__version__}
    (OUT/'PROTOCOL_V1.json').write_text(json.dumps(protocol,indent=2)+'\n')
    prepared={}; audit=[]
    for c,t in cells:
        stem=f'{c}__{t}'; d=load_cell(c,t)
        b=predict(d,['M0','MCV'])
        y=d.pair_error.to_numpy(int)
        saved={'M0':d.p0_saved.to_numpy(float),'MCV':d.p1_saved.to_numpy(float)}
        row={'cell':stem,'records':len(d),'images':d.image_id.nunique(),'sha_groups':d.sha256.nunique(),'P2':stem in AFFECTED}
        ok=True
        for name in saved:
            err=np.abs(b[name]-saved[name])
            row[name+'_max_abs_error']=float(err.max())
            row[name+'_mean_abs_error']=float(err.mean())
            ok &= err.mean()<=REPRO_MEAN_TOL
        for ep,mask in [('ALL',np.ones(len(y),bool)),('LOW25',d.low25.to_numpy(bool))]:
            for name in saved:
                old=float(loss(y[mask],saved[name][mask]).mean())
                new=float(loss(y[mask],b[name][mask]).mean())
                row[f'{ep}_{name}_saved_LL']=old
                row[f'{ep}_{name}_refit_LL']=new
                row[f'{ep}_{name}_delta_LL']=new-old
                ok &= abs(new-old)<=REPRO_LL_TOL
            old=row[f'{ep}_MCV_saved_LL']-row[f'{ep}_M0_saved_LL']
            new=row[f'{ep}_MCV_refit_LL']-row[f'{ep}_M0_refit_LL']
            row[f'{ep}_saved_contrast']=old
            row[f'{ep}_refit_contrast']=new
            row[f'{ep}_contrast_discrepancy']=new-old
            ok &= abs(new-old)<=REPRO_LL_TOL
        row['comparability_pass']=bool(ok)
        audit.append(row)
        prepared[stem]=(d,b)
        print(f'BASELINE {stem}: {"PASS" if ok else "REVIEW"}; max contrast discrepancy {max(abs(row[e+"_contrast_discrepancy"]) for e in ["ALL","LOW25"]):.3g}',flush=True)
    pd.DataFrame(audit).to_csv(OUT/'BASELINE_RECONSTRUCTION_V1.csv',index=False)
    (OUT/'BASELINE_INPUT_HASH_LEDGER.json').write_text(json.dumps(ledger,indent=2)+'\n')
    require(all(r['comparability_pass'] for r in audit),'Baseline comparability failed; inspect complete 15-cell audit. No new models fitted.')
    print('ALL15_BASELINES_RECONSTRUCTED',flush=True)
    allmetrics=[]; allcontrasts=[]; arrays={}
    for k,(stem,(d,pred)) in enumerate(prepared.items()):
        pred.update(predict(d,[name for name in SPECS if name not in pred])); y=d.pair_error.to_numpy(int); low=d.low25.to_numpy(bool)
        for endpoint,mask in [('ALL',np.ones(len(d),bool)),('LOW25',low)]:
            for name,p in pred.items(): allmetrics.append({'cell':stem,'endpoint':endpoint,'model':name,'records':int(mask.sum()),**metrics(y[mask],p[mask])})
        rows,boot=bootstrap(d,pred,np.random.default_rng(np.random.SeedSequence([SEED,k])))
        allcontrasts.extend({'cell':stem,**r} for r in rows); arrays[stem]=boot
        out=d[KEYS+['sha256','fold_analysis','pair_error','low25']].copy()
        out['M0_historical_saved']=d.p0_saved
        out['MCV_historical_saved']=d.p1_saved
        for name,p in pred.items(): out[name]=p
        out.to_csv(OUT/(stem+'_oof.csv.gz'),index=False,compression='gzip')
        print(f'CELL COMPLETE {stem} ({k+1}/15)',flush=True)
    m=pd.DataFrame(allmetrics); c=pd.DataFrame(allcontrasts)
    require(len(m)==420 and len(c)==720,'Incomplete result population')
    m.to_csv(OUT/'CELL_METRICS_V1.csv',index=False); c.to_csv(OUT/'CELL_CONTRASTS_V1.csv',index=False)
    c['config']=c.cell.str.split('__').str[0]
    g=c.groupby(['config','endpoint','treatment','comparator'],as_index=False).agg(delta_LL=('delta_LL','mean'),negative_cells=('delta_LL',lambda x:int((x<0).sum())),cells=('cell','size'))
    g.to_csv(OUT/'CONFIG_CONTRASTS_V1.csv',index=False)
    summary=c.groupby(['endpoint','treatment','comparator'],as_index=False).agg(equal_cell_delta_LL=('delta_LL','mean'),negative_cells=('delta_LL',lambda x:int((x<0).sum())),cells=('cell','size'))
    summary.to_csv(OUT/'DESCRIPTIVE_CONTRASTS_V1.csv',index=False)
    m.groupby(['endpoint','model'],as_index=False)[['NLL','Brier','AUROC','AUPRC','adaptive_ECE_15bin','AURC','risk_at_50pct_coverage','risk_at_80pct_coverage','risk_at_90pct_coverage']].mean().to_csv(OUT/'DESCRIPTIVE_METRICS_V1.csv',index=False)
    np.savez_compressed(OUT/'SHA_BOOTSTRAP_V1.npz',**arrays)
    (OUT/'INPUT_HASH_LEDGER_V1.json').write_text(json.dumps(ledger,indent=2)+'\n')
    (OUT/'OUTPUT_SHA256SUMS.txt').write_text(''.join(f'{sha(p)}  {p.name}\n' for p in sorted(OUT.iterdir()) if p.is_file()))
    print(summary[(summary.treatment.isin(['MCV','MENS','MENS_CV']))].to_string(index=False),flush=True)
    print('FINAL_OFFLINE_COMPARISONS_COMPLETE',flush=True)

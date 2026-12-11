"""Figure: robustness of the incremental qCV effect (D1 seeds, D3 severities, target dependence).
Inputs are the verified server outputs (CONFIG_RESULTS_D1_V1.csv, CONFIG_RESULTS_D3_V1.csv,
SEED_SUMMARY_D1_V1.csv, SEVERITY_SUMMARY_D3_V1.csv) and the per-cell values printed in
D1_full.log / D3_analysis.log. ALL endpoint. Negative values favour qCV."""
import re, sys, pandas as pd, numpy as np, matplotlib
from matplotlib.ticker import FuncFormatter
matplotlib.use('Agg'); import matplotlib.pyplot as plt
import os
ROOT=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root
B=os.path.join(ROOT,'results')+'/'
BLUE, ORANGE, INK, GREY = '#2a6fdb', '#c25e00', '#191919', '#666666'
CFG = ['D3FER_AffectNet','FERMam_AffectNet','FERMam_RAF','POSTERPP_AffectNet','POSTERPP_RAF']
LAB = {'D3FER_AffectNet':'D$^3$FER/A7','FERMam_AffectNet':'FERMam/A7','FERMam_RAF':'FERMam/RAF',
       'POSTERPP_AffectNet':'POSTER++/A7','POSTERPP_RAF':'POSTER++/RAF'}
COL = {c:(ORANGE if c.endswith('RAF') else BLUE) for c in CFG}
MK = {'D3FER':'D','FERMam':'s','POSTERPP':'o'}
mk = lambda c: MK[c.split('_')[0]]
c1 = pd.read_csv(B+'D1/CONFIG_RESULTS_D1_V1.csv'); c1 = c1[c1.endpoint=='ALL']
c3 = pd.read_csv(B+'D3/CONFIG_RESULTS_D3_V1.csv'); c3 = c3[c3.endpoint=='ALL']
s1 = pd.read_csv(B+'D1/SEED_SUMMARY_D1_V1.csv'); s1 = s1[s1.endpoint=='ALL']
s3 = pd.read_csv(B+'D3/SEVERITY_SUMMARY_D3_V1.csv'); s3 = s3[s3.endpoint=='ALL']
cells = pd.read_csv(B+'D1/CELL_RESULTS_D1_V1.csv')
cells = cells[cells.endpoint=='ALL'].rename(columns={'delta_LL':'dLL'})[['seed','config','target','dLL']]
assert len(cells)==75
plt.rcParams.update({'font.family':'serif','pdf.fonttype':42,'font.size':7.5,'axes.edgecolor':GREY,'axes.labelcolor':INK,
    'xtick.color':GREY,'ytick.color':GREY,'axes.linewidth':0.6,'xtick.major.width':0.6,'ytick.major.width':0.6})
fig, ax = plt.subplots(1, 3, figsize=(7.16, 2.35), gridspec_kw={'width_ratios':[1.25,1,1.1]})
for a in ax:
    a.axhline(0, color=GREY, lw=0.6, ls=(0,(3,2)), zorder=0); a.grid(axis='y', color='#e6e6e6', lw=0.5); a.set_axisbelow(True)
    for s in ['top','right']: a.spines[s].set_visible(False)
# (a) seeds per configuration
for k, c in enumerate(CFG):
    d = c1[c1.config==c].sort_values('seed'); x = k + np.linspace(-0.22, 0.22, len(d))
    ax[0].plot(x, d.delta_LL, ls='none', marker=mk(c), ms=4.5, mfc='white', mec=COL[c], mew=1.0)
    ax[0].plot([k-0.3, k+0.3], [d.delta_LL.mean()]*2, color=COL[c], lw=2, solid_capstyle='round')
ax[0].set_xticks(range(5)); ax[0].set_xticklabels([LAB[c] for c in CFG], rotation=30, ha='right')
ax[0].set_ylabel(r'$\Delta$LL, all records ($\times10^{-3}$)')
ax[0].set_title('(a) Five training seeds (42–46)', fontsize=8, color=INK, loc='left')
# (b) severity
s2cfg = c1[c1.seed==42].set_index('config').delta_LL
for c in CFG:
    y = [c3[(c3.severity==1)&(c3.config==c)].delta_LL.iloc[0], s2cfg[c], c3[(c3.severity==3)&(c3.config==c)].delta_LL.iloc[0]]
    ax[1].plot([1,2,3], y, color=COL[c], lw=1.2, marker=mk(c), ms=4, mfc='white', mew=1.0, alpha=0.9)
pool = [(1, s3[s3.severity==1].iloc[0]), (2, s1[s1.seed==42].iloc[0]), (3, s3[s3.severity==3].iloc[0])]
for x, r in pool:
    ax[1].errorbar(x+0.18, r.reml_mu, yerr=[[r.reml_mu-r.reml_ci_low],[r.reml_ci_high-r.reml_mu]], fmt='D', ms=4.5,
                   color=INK, mfc=INK, elinewidth=1.0, capsize=2)
ax[1].set_xticks([1,2,3]); ax[1].set_xticklabels(['1\nmilder','2\nprimary','3\nstronger']); ax[1].set_xlim(0.6,3.5)
ax[1].set_title('(b) Severity (seed 42)', fontsize=8, color=INK, loc='left')
# (c) target dependence across all 75 seed-cells
TG = ['expw','fer2013','rafdb','affectnet7']; TL = {'expw':'ExpW','fer2013':'FER2013','rafdb':'RAF-DB','affectnet7':'AffectNet-7'}
rng = np.random.default_rng(0)
for k, t in enumerate(TG):
    d = cells[cells.target==t]
    for c in CFG:
        e = d[d.config==c]
        if len(e)==0: continue
        ax[2].plot(k + rng.uniform(-0.25, 0.25, len(e)), e.dLL, ls='none', marker=mk(c), ms=3.6, mfc='white', mec=COL[c], mew=0.9)
    neg = int((d.dLL<0).sum()); ax[2].text(k, 0.0016, f'{neg}/{len(d)}', ha='center', fontsize=6.5, color=INK)
ax[2].set_xticks(range(4)); ax[2].set_xticklabels([TL[t] for t in TG], rotation=30, ha='right'); ax[2].set_ylim(top=0.0024)
ax[2].set_title('(c) Seed–cell effects by target', fontsize=8, color=INK, loc='left')
for a in ax: a.yaxis.set_major_formatter(FuncFormatter(lambda v,_: f'{v*1000:g}'))
# shared legend
from matplotlib.lines import Line2D
h = [Line2D([],[],color=BLUE,lw=2,label='Source: AffectNet-7'), Line2D([],[],color=ORANGE,lw=2,label='Source: RAF-DB'),
     Line2D([],[],ls='none',marker='o',mfc='white',mec=GREY,label='POSTER++'), Line2D([],[],ls='none',marker='s',mfc='white',mec=GREY,label='FERMam'),
     Line2D([],[],ls='none',marker='D',mfc='white',mec=GREY,label='D$^3$FER'),
     Line2D([],[],ls='none',marker='D',color=INK,label='Pooled REML/HK (b)')]
fig.legend(handles=h, loc='upper center', ncol=6, frameon=False, fontsize=7, bbox_to_anchor=(0.5, 1.03))
fig.tight_layout(rect=(0,0,1,0.93), w_pad=1.2)
fig.savefig(os.path.join(ROOT,'Figure4_qCV_robustness.pdf'), metadata={'CreationDate': None})
print('ok', cells.groupby('target').dLL.apply(lambda x:(x<0).sum()).to_dict())

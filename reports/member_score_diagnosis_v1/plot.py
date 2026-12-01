"""Saved-log mechanism figures, all cases chosen by declared outcome rules."""
from pathlib import Path
import json,gzip,csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parent
m=json.loads((R/'summary/metrics.json').read_text());domains=list(csv.DictReader((R/'summary/per_domain.csv').open()));names=['B','D','G','D_keep','G_keep'];colors=['#477fa2','#4a8d62','#ca9845','#79ab8a','#dbb77b']
fig,axes=plt.subplots(2,2,figsize=(13,9),layout='constrained')
ax=axes[0,0];x=np.arange(5);values=[m[n]['success_rate@5px']*100 for n in names];ax.bar(x,values,color=colors)
for i,v in enumerate(values):ax.text(i,v+.6,f'{v:.2f}',ha='center')
ax.set_xticks(x,names);ax.set_ylim(0,max(values)*1.22);ax.set_title('SR@5px: fixed domain counts vs global counts');ax.set_ylabel('all 952 pairs (%)')
ax=axes[0,1]
for side,color in [('source','#477fa2'),('target','#ca9845')]:
 values=[m[n]['per_pair_stats'][f'GT3_{side}_hull']['mean'] for n in names];offset=-.17 if side=='source' else .17;ax.bar(x+offset,values,.34,label=side,color=color)
ax.set_xticks(x,names);ax.set_ylim(0,.55);ax.set_title('Actual GT3-correct spatial support');ax.set_ylabel('mean convex hull area / 255^2');ax.legend()
ax=axes[1,0];score=np.array([float(d['score_mean']) for d in domains]);delta=np.array([int(d['G_delta_k']) for d in domains]);change=np.array([int(d['G_GT5_existing'])-int(d['B_GT5_existing']) for d in domains])
# Plot every 7th row, fixed deterministic display subsample; statistics use all rows.
idx=np.arange(0,len(score),7);sc=ax.scatter(score[idx],delta[idx],c=change[idx],cmap='coolwarm',vmin=-3,vmax=3,s=6,alpha=.25);fig.colorbar(sc,ax=ax,label='G - B GT5 points per domain');ax.set_title('Allocation vs original mean score (display: every 7th domain)');ax.set_xlabel('original mean member score');ax.set_ylabel('G - B domain cardinality');ax.axhline(0,c='gray',lw=.5)
ax=axes[1,1]
for name,color in zip(names,colors):
 h=m[name]['correct_source_HHI'];ax.scatter(m[name]['per_pair_stats']['correct5']['mean'],m[name]['per_pair_stats']['objective']['mean'],s=70,color=color,label=name)
ax.set_xlabel('mean actual GT5-correct correspondences');ax.set_ylabel('mean original-score objective');ax.set_title('Higher score objective vs geometric quality');ax.legend()
for ax in axes.flat:ax.spines[['top','right']].set_visible(False)
fig.savefig(R/'mechanism_summary.png',dpi=180);fig.savefig(R/'mechanism_summary.svg');plt.close(fig)
for case in json.loads((R/'summary/cases.json').read_text()):
 with gzip.open(R/'full952/pairs'/f"{case['index']:04d}.json.gz",'rt') as f:r=json.load(f)
 fig,axes=plt.subplots(2,3,figsize=(15,9),layout='constrained')
 for name,ax in zip(names,axes.flat):
  log=r['paths'][name];pts=[p for p in log['points'] if p['valid']];xy=np.array([p['source'] for p in pts]);error=np.array([p['after_px'] for p in pts]);n=int((error<5).sum());ev=log['evaluation'];rmse='failed' if ev['rmse_px'] is None else f"{ev['rmse_px']:.2f}px"
  if len(xy):ax.scatter(xy[:,0],xy[:,1],s=14,c=np.where(error<3,'#258450',np.where(error<5,'#dd9c34','#bf4848')))
  ax.set_title(f'{name}: SR RMSE={rmse}; GT5={n}\nK={len(log["points"])}',fontsize=10);ax.set_xlim(-4,260);ax.set_ylim(260,-4);ax.set_aspect('equal');ax.set_xlabel('optical source x (px)');ax.set_ylabel('y (px)');ax.grid(alpha=.15)
 ax=axes.flat[-1];dom=r['domain_audit'];k=np.array([d['B_count'] for d in dom]);kg=np.array([d['G_count'] for d in dom]);hist=np.zeros((5,5),int)
 for a,b in zip(k,kg):hist[a,b]+=1
 ax.imshow(hist,cmap='Blues',origin='lower',vmin=0)
 for a in range(5):
  for b in range(5):ax.text(b,a,str(hist[a,b]),ha='center',va='center',fontsize=10,color='white' if hist[a,b]>hist.max()*.55 else 'black')
 ax.set_xticks(range(5));ax.set_yticks(range(5));ax.set_xlabel('G domain cardinality');ax.set_ylabel('B domain cardinality');ax.set_title('Domain count transition; D counts equal B')
 fig.suptitle(f"{case['pair_id']} | {case['label']}\nGreen <3px, amber 3-5px, red >=5px; all use unchanged backend, no GT in selection",fontsize=12)
 fig.savefig(R/f"case_{case['label']}_{case['index']:04d}.png",dpi=150);plt.close(fig)
print('Saved mechanism summary and',len(json.loads((R/'summary/cases.json').read_text())),'declared cases')

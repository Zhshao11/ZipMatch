"""Saved paired fixed-K figures, no new experiments."""
from pathlib import Path
import csv,gzip,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parent
metrics=json.loads((R/'summary/metrics.json').read_text());constraints=list(csv.DictReader((R/'summary/per_pair_constraints.csv').open()));rows=list(csv.DictReader((R/'summary/per_pair_metrics.csv').open()));cost=json.loads((R/'summary/costs.json').read_text())
by_index={(r['index'],r['path']):r for r in rows};names=['normal_B','fixed_K'];colors=['#447fa2','#ce9443']
fig,axes=plt.subplots(2,2,figsize=(12,8),layout='constrained')
ax=axes[0,0];x=np.arange(2);w=.32
for i,t in enumerate([3,5]):
 vals=[metrics[n][f'success_rate@{t}px']*100 for n in names];ax.bar(x+(i-.5)*w,vals,w,label=f'SR@{t}px')
 for j,v in enumerate(vals):ax.text(j+(i-.5)*w,v+.5,f'{v:.2f}',ha='center',fontsize=10)
ax.set_xticks(x,['Normal B','Exact fixed K']);ax.set_ylim(0,40);ax.set_ylabel('all 952 pairs (%)');ax.set_title('Same S2, original scores and exact per-image K');ax.legend()
ax=axes[0,1];delta=[float(r['delta']) for r in constraints];correct=[int(by_index[(r['index'],'fixed_K')]['post_correct5'])-int(by_index[(r['index'],'normal_B')]['post_correct5']) for r in constraints]
ax.scatter(delta,correct,s=8,alpha=.4,c='#447fa2');ax.axhline(0,c='gray',lw=.7);ax.set_xlabel('exact original similarity objective gain');ax.set_ylabel('change in GT residual <5px points');ax.set_title('Objective gain need not improve correspondences')
ax=axes[1,0]
for side,color in [('source','#447fa2'),('target','#ce9443')]:
 vals=[metrics[n]['per_pair_stats'][f'post_GT3_{side}_hull']['mean'] for n in names];offset=-.16 if side=='source' else .16;ax.bar(x+offset,vals,.32,label=side,color=color)
 for j,v in enumerate(vals):ax.text(j+offset,v+.01,f'{v:.3f}',ha='center')
ax.set_xticks(x,['Normal B','Exact fixed K']);ax.set_ylim(0,.6);ax.set_ylabel('mean convex hull area / 255^2');ax.set_title('Actual GT3-correct point spatial coverage');ax.legend()
ax=axes[1,1];vals=[cost[n]['median_ms'] for n in names];ax.bar(x,vals,color=colors)
for j,v in enumerate(vals):ax.text(j,v+.5,f'{v:.2f} ms',ha='center')
ax.set_xticks(x,['Normal B','Exact fixed K']);ax.set_ylim(0,max(vals)*1.25);ax.set_ylabel('CPU uint8 -> affine latency (ms)');ax.set_title('Deployment-equivalent median, live B recovery for K included')
for ax in axes.flat:ax.spines[['top','right']].set_visible(False)
fig.savefig(R/'summary_figure.png',dpi=180);fig.savefig(R/'summary_figure.svg');plt.close(fig)
for case in json.loads((R/'summary/cases.json').read_text()):
 with gzip.open(R/'full952/pairs'/f"{case['index']:04d}.json.gz",'rt') as f:r=json.load(f)
 fig,axes=plt.subplots(1,2,figsize=(10,5),layout='constrained')
 for ax,n in zip(axes,names):
  log=r['paths'][n];pts=[p for p in log['points'] if p['valid']];x=np.asarray([p['source'] for p in pts]);err=np.array([p['after_px'] for p in pts]);ax.scatter(x[:,0],x[:,1],c=np.where(err<3,'#24884f',np.where(err<5,'#d89a32','#bd4444')),s=13)
  ax.set_title(f"{n}: K={r['constraint_audit']['K']}\nRMSE={log['evaluation']['rmse_px']:.2f}px; GT5={log['geometry']['gt_residual_inliers5']}");ax.set_xlim(-4,260);ax.set_ylim(260,-4);ax.set_aspect('equal');ax.grid(alpha=.15);ax.set_xlabel('optical x (px)');ax.set_ylabel('optical y (px)')
 fig.suptitle(f"{r['pair_id']}: {case['label']}; green <3px, amber 3-5px, red >=5px\nObjective gain={r['constraint_audit']['objective_delta']:.4f}; no GT used for selection",fontsize=10)
 fig.savefig(R/f"case_{case['index']:04d}.png",dpi=160);plt.close(fig)
print('Rendered paired quality/cost and cases')

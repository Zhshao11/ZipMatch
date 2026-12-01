"""Frozen saved-log visuals: summary plus rule-selected gain/loss/no-change cases."""
import json,gzip
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

R=Path(__file__).resolve().parent
m=json.loads((R/'summary/metrics.json').read_text());cost=json.loads((R/'summary/cost_summary.json').read_text())
names=['B','D0','G0','C','H'];x=np.arange(5);colors=['#527e9e','#6e9c75','#c38b43','#8d75ad','#488f95']
fig,axes=plt.subplots(2,3,figsize=(16,9),layout='constrained')
ax=axes[0,0];values=[100*m[n]['success_rate@5px'] for n in names];ax.bar(x,values,color=colors)
for i,v in enumerate(values):ax.text(i,v+.5,f'{v:.2f}',ha='center')
ax.set_ylim(0,max(values)*1.2);ax.set_xticks(x,names);ax.set_title('SR@5px (all 952 pairs)');ax.set_ylabel('%')
for ax,metric,title in [(axes[0,1],'correct5','Actual GT5-correct points'),(axes[1,1],'raw_score','Original raw objective')]:
 values=[m[n]['per_pair_stats'][metric]['mean'] for n in names];ax.bar(x,values,color=colors);ax.set_xticks(x,names);ax.set_title(title)
for ax,prefix,title in [(axes[0,2],'coarse','All coarse member coverage'),(axes[1,0],'correct','Actual GT5-correct coverage')]:
 for offset,side,color in [(-.17,'source','#527e9e'),(.17,'target','#c38b43')]:
  values=[m[n]['per_pair_stats'][prefix+'_'+side+'_occupied']['mean'] for n in names];ax.bar(x+offset,values,.34,color=color,label=side)
 ax.set_xticks(x,names);ax.set_ylim(0,17);ax.set_title(title);ax.set_ylabel('occupied 4x4 cells');ax.legend()
ax=axes[1,2]
for offset,key,color,label in [(-.17,'end_to_end_ms','#527e9e','median'),(.17,'end_to_end_ms','#c38b43','P90')]:
 values=[cost[n][key]['median' if offset<0 else 'p90'] for n in names];ax.bar(x+offset,values,.34,color=color,label=label)
ax.set_xticks(x,names);ax.set_title('Instrumented standalone cost24');ax.set_ylabel('ms, includes live B for controls');ax.legend()
for ax in axes.flat:ax.spines[['top','right']].set_visible(False)
fig.savefig(R/'controls_summary.png',dpi=170);fig.savefig(R/'controls_summary.svg');plt.close(fig)

for case in json.loads((R/'summary/cases.json').read_text()):
 if case['index'] is None:continue
 with gzip.open(R/'full952/pairs'/f"{case['index']:04d}.json.gz",'rt') as f:r=json.load(f)
 fig,axes=plt.subplots(2,5,figsize=(19,10),layout='constrained')
 fig.set_constrained_layout_pads(w_pad=.08,h_pad=.12,hspace=.12,wspace=.03)
 for col,name in enumerate(names):
  log=r['paths'][name];points=[p for p in log['points'] if p['valid']];err=np.array([p['after_px'] for p in points]);ev=log['evaluation'];rmse='failed' if ev['rmse_px'] is None else f"{ev['rmse_px']:.2f}px";a=r['allocation']['method_audit'][name]
  for row,side in enumerate(['source','target']):
   ax=axes[row,col];xy=np.array([p[side] for p in points]);good=err<5
   if len(xy):ax.scatter(xy[:,0],xy[:,1],s=12,c=np.where(good,'#2e8b57','#bc4e47'))
   ax.set_xlim(-4,260);ax.set_ylim(260,-4);ax.set_aspect('equal');ax.set_xticks([0,64,128,192,256]);ax.set_yticks([0,64,128,192,256]);ax.grid(alpha=.18)
   ax.set_title(f'{name}: RMSE={rmse}; GT5={int(good.sum())}\n{side} coarse coverage={a[side+"_occupied"]}/16',fontsize=10)
   ax.set_xlabel(side+' x (px)');ax.set_ylabel('y (px)')
 fig.suptitle(f"{case['label']} | {case['pair_id']} | K={r['K']}\nGreen: actual refined residual <5px; red: >=5px. GT only colors saved predictions.",fontsize=12)
 fig.savefig(R/f"case_{case['label']}_{case['index']:04d}.png",dpi=145);plt.close(fig)
print('Saved controls summary and predeclared case panels')

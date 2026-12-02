"""Scientific saved-output charts; cases selected by fixed comparison rules."""
import json,gzip
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parent;m=json.loads((R/'summary/metrics.json').read_text());cost=json.loads((R/'summary/cost_summary.json').read_text())
names=['B','D0','G0','C','Q','E1','E2','E3','A_anchor','A_anchor_explorer'];labels=['B','D0','G0','C','Q','E1','E2','E3','A anc','A anc+exp'];x=np.arange(len(names));colors=['#567d9c','#6b9575','#bc8c46','#9279ae','#498f98','#799aa0','#9a9860','#b47f76','#6c88b0','#4c9b7a']
fig,axes=plt.subplots(2,3,figsize=(18,10),layout='constrained')
ax=axes[0,0];values=[100*m[n]['success_rate@5px'] for n in names];ax.bar(x,values,color=colors)
for i,v in enumerate(values):ax.text(i,v+.4,f'{v:.1f}',ha='center',fontsize=9)
ax.set_ylim(0,max(values)*1.2);ax.set_title('SR@5px: all 952 diagnostic pairs');ax.set_ylabel('%')
for ax,key,title in [(axes[0,1],'correct5','Actual GT5-correct correspondences'),(axes[1,1],'active_domains','Domains retaining selected members')]:
 ax.bar(x,[m[n]['per_pair_stats'][key]['mean'] for n in names],color=colors);ax.set_title(title)
for ax,prefix,title in [(axes[0,2],'correct','Actual GT5-correct grid occupancy'),(axes[1,0],'coarse','All coarse-member grid occupancy')]:
 for off,side,color in [(-.17,'source','#567d9c'),(.17,'target','#bc8c46')]:ax.bar(x+off,[m[n]['per_pair_stats'][prefix+'_'+side+'_occupied']['mean'] for n in names],.34,label=side,color=color)
 ax.set_ylim(0,17);ax.set_ylabel('occupied cells /16');ax.set_title(title);ax.legend()
ax=axes[1,2]
for off,key,color in [(-.17,'median','#567d9c'),(.17,'p90','#bc8c46')]:ax.bar(x+off,[cost[n]['end_to_end_ms'][key] for n in names],.34,label=key,color=color)
ax.set_title('Instrumented standalone cost24');ax.set_ylabel('ms, controls include live B/K');ax.legend()
for ax in axes.flat:ax.set_xticks(x,labels,rotation=35,ha='right');ax.spines[['top','right']].set_visible(False)
fig.savefig(R/'strategies_summary.png',dpi=170);fig.savefig(R/'strategies_summary.svg');plt.close(fig)
for case in json.loads((R/'summary/cases.json').read_text()):
 with gzip.open(R/'full952/pairs'/f"{case['index']:04d}.json.gz",'rt') as f:r=json.load(f)
 selected=['B','G0','C',case['method']] if case['method']!='all' else ['B','C','Q','A_anchor_explorer'];selected=list(dict.fromkeys(selected));fig,axes=plt.subplots(2,len(selected),figsize=(4.6*len(selected),10),layout='constrained',squeeze=False);fig.set_constrained_layout_pads(w_pad=.08,h_pad=.12,hspace=.12,wspace=.04)
 for col,name in enumerate(selected):
  log=r['paths'][name];pts=[p for p in log['points'] if p['valid']];err=np.array([p['after_px'] for p in pts]);ev=log['evaluation'];rmse='failed' if ev['rmse_px'] is None else f"{ev['rmse_px']:.2f}px"
  for row,side in enumerate(['source','target']):
   ax=axes[row,col];xy=np.array([p[side] for p in pts])
   if len(xy):ax.scatter(xy[:,0],xy[:,1],s=15,c=np.where(err<5,'#2c8758','#bd5149'))
   ax.set_xlim(-4,260);ax.set_ylim(260,-4);ax.set_aspect('equal');ax.set_xticks([0,64,128,192,256]);ax.set_yticks([0,64,128,192,256]);ax.grid(alpha=.17);ax.set_title(f'{name}: RMSE={rmse}, GT5={int((err<5).sum())}',fontsize=11);ax.set_xlabel(side+' x px');ax.set_ylabel('y px')
 fig.suptitle(f"{case['label']} | {r['pair_id']} | K={r['K']}\nGT only colors saved actual refined outputs: green <5px; red >=5px",fontsize=13)
 fig.savefig(R/f"case_{case['label']}_{case['index']:04d}.png",dpi=145);plt.close(fig)
print('Saved strategies summary and representative cases')

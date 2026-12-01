"""Standalone research figure from saved aggregates, no inference."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
root=Path(__file__).resolve().parent
s=json.loads((root/'summary/stage_summary.json').read_text());m=json.loads((root/'summary/final_metrics.json').read_text())
fig,axes=plt.subplots(1,2,figsize=(12,4.5),layout='constrained')
ax=axes[0];names=['G','H1','H2','H3','H4'];y=[s[k] for k in names]
ax.bar(names,y,color=['#999999','#447fa2','#447fa2','#d99a3b','#478458'])
for i,v in enumerate(y):ax.text(i,v+s['G']*.015,f'{v:,}\n{v/s["G"]*100:.2f}%',ha='center',fontsize=9)
ax.set_ylim(0,s['G']*1.18);ax.set_title('B: unique nominal grid correspondences');ax.set_ylabel('count (not registration SR upper bound)');ax.spines[['top','right']].set_visible(False)
ax=axes[1];paths=['A1','B','B_diag_member_selection','B_diag_candidate_selection','B_diag_candidate_and_member'];x=np.arange(len(paths));w=.32
for i,(t,color) in enumerate([(3,'#447fa2'),(5,'#d99a3b')]):
    values=[m[p][f'success_rate@{t}px']*100 for p in paths]
    ax.bar(x+(i-.5)*w,values,w,color=color,label=f'SR@{t}px')
    for xx,v in zip(x+(i-.5)*w,values):ax.text(xx,v+1,f'{v:.1f}',ha='center',fontsize=8)
ax.axvspan(1.5,4.5,color='#bcbcbc',alpha=.13,zorder=-1);ax.text(3,106,'GT-assisted offline diagnostics',ha='center',fontsize=9)
ax.set_xticks(x,['A1','B','GT member','GT candidate','GT both'],rotation=18);ax.set_ylim(0,113);ax.set_ylabel('all 952 pairs (%)');ax.set_title('Fixed production vs bounded GT replay');ax.legend(loc='upper left',fontsize=8);ax.spines[['top','right']].set_visible(False)
fig.savefig(root/'summary_figure.png',dpi=180);fig.savefig(root/'summary_figure.svg');plt.close(fig)
print('Saved summary figure')

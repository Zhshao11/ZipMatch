"""Plot only saved ablation aggregates."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
R=Path(__file__).resolve().parent;m=json.loads((R/'summary/metrics.json').read_text())
paths=['mutual','hungarian','mutual_geometry','hungarian_geometry','oracle'];names=['Mutual NN','Hungarian','Mutual + geom.','Hungarian + geom.','GT Oracle'];colors=['#467faa','#467faa','#c9913f','#c9913f','#777777']
fig,axes=plt.subplots(1,2,figsize=(12,4.8),layout='constrained')
for ax,vals,title,ylabel in [(axes[0],[m[p]['success_rate@5px']*100 for p in paths],'Registration SR@5px (all 952 pairs)','SR@5px (%)'),(axes[1],[m[p]['mean_points'] for p in paths],'Actual output count (same fixed S2)','mean final correspondences')]:
    ax.bar(range(5),vals,color=colors)
    for i,v in enumerate(vals):ax.text(i,v+max(vals)*.025,f'{v:.2f}',ha='center',fontsize=10)
    ax.set_xticks(range(5),names,rotation=20,ha='right');ax.set_ylim(0,max(vals)*1.2);ax.set_ylabel(ylabel);ax.set_title(title);ax.spines[['top','right']].set_visible(False)
fig.suptitle('Geometry = coarse affine RANSAC before frozen refinement; Oracle is GT-assisted only',fontsize=11)
fig.savefig(R/'ablation.png',dpi=180);fig.savefig(R/'ablation.svg');plt.close(fig)

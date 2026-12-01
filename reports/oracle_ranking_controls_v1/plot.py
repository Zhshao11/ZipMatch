"""Saved-log research figures: exact quotas, quality and spatial support."""
import argparse,gzip,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

R=Path(__file__).resolve().parent
M=json.loads((R/'summary/metrics.json').read_text());S=json.loads((R/'summary/spatial_coverage.json').read_text())
paths=['E0','E1','E2','E3'];names=['E0 mutual','E1 GT, reuse','E2 GT, 1-to-1','E3 descriptor'];colors=['#447fa2','#d59b42','#4c8c63','#876697'];x=np.arange(4)
fig,axes=plt.subplots(2,2,figsize=(12,8.5),layout='constrained')
for ax,values,title,unit in [(axes[0,0],[M[p]['success_rate@5px']*100 for p in paths],'Registration SR@5px','% of all 952 image pairs'),(axes[0,1],[M[p]['purity_micro']*100 for p in paths],'Nominal member purity (before refinement)','% selected unique member pairs')]:
    ax.bar(x,values,color=colors)
    for i,v in enumerate(values):ax.text(i,v+max(values)*.02,f'{v:.2f}',ha='center')
    ax.set_xticks(x,names,rotation=12);ax.set_ylim(0,max(values)*1.18);ax.set_ylabel(unit);ax.set_title(title);ax.spines[['top','right']].set_visible(False)
ax=axes[1,0];w=.32
for i,(side,color) in enumerate([('source','#447fa2'),('target','#d59b42')]):
    values=[S[p]['coverage_nominal_correct'][side]['hull_area_fraction']['mean'] for p in paths]
    ax.bar(x+(i-.5)*w,values,w,label=side,color=color)
    for j,v in enumerate(values):ax.text(j+(i-.5)*w,v+.01,f'{v:.3f}',ha='center',fontsize=9)
ax.set_xticks(x,names,rotation=12);ax.set_ylim(0,.8);ax.set_ylabel('mean convex hull area / 255^2');ax.set_title('Unique nominal-correct endpoints');ax.legend();ax.spines[['top','right']].set_visible(False)
ax=axes[1,1];errors={p:[] for p in paths};heat={p:{side:np.zeros((32,32)) for side in ['source','target']} for p in paths};cases=[]
for file in sorted((R/'full952/pairs').glob('*.json.gz')):
    with gzip.open(file,'rt') as f:r=json.load(f)
    for p in paths:
        q=r['paths'][p]['member_quality'];errors[p].extend(q['coarse_error_values_px'])
        selected=r['paths'][p]['selected_records'];mask=q['nominal_correct_mask']
        for side in ['source','target']:
            ids=sorted({row[side] for row,ok in zip(selected,mask) if ok})
            if ids:
                ids=np.asarray(ids);heat[p][side][ids//32,ids%32]+=1/len(ids)
    a,b=r['paths']['E1']['evaluation']['success']['5'],r['paths']['E2']['evaluation']['success']['5']
    if (a,b) in [(True,False),(False,True)] and not any(c['E1_success']==a and c['E2_success']==b for c in cases):cases.append(dict(index=r['index'],pair_id=r['pair_id'],E1_success=a,E2_success=b))
for p,c in zip(paths,colors):
    v=np.sort(errors[p]);ax.plot(v,np.arange(1,len(v)+1)/len(v),label=p,color=c)
ax.set_xlim(0,16);ax.set_ylim(0,1);ax.set_xlabel('coarse GT residual (px), truncated display');ax.set_ylabel('CDF over selected pairs');ax.set_title('Coarse residual, identical per-image quotas');ax.legend();ax.grid(alpha=.2)
fig.suptitle('E1/E2 use GT only for selection; all four have exactly the same per-image quota',fontsize=12)
fig.savefig(R/'quality_summary.png',dpi=180);fig.savefig(R/'quality_summary.svg');plt.close(fig)
fig,axes=plt.subplots(2,4,figsize=(13,7),layout='constrained')
maxvalue=max(a.max()/952 for p in paths for a in heat[p].values())
for row,side in enumerate(['source','target']):
    for col,p in enumerate(paths):
        ax=axes[row,col];im=ax.imshow(heat[p][side]/952,vmin=0,vmax=maxvalue,cmap='magma',extent=[-.5,255.5,255.5,-.5]);ax.set_title(f'{p} {side}');ax.set_xlabel('x (px)');ax.set_ylabel('y (px)')
fig.colorbar(im,ax=axes,label='mean per-image normalized mass of unique nominal-correct endpoints',shrink=.8)
fig.suptitle('Spatial distribution after deduplicating endpoints and normalizing each image pair\nEmpty nominal-correct sets contribute zero; source/target are shown separately',fontsize=11)
fig.savefig(R/'spatial_heatmaps.png',dpi=180);fig.savefig(R/'spatial_heatmaps.svg');plt.close(fig)
(R/'coverage_cases.json').write_text(json.dumps(cases,indent=2)+'\n')
for case in cases:
    with gzip.open(R/'full952/pairs'/f"{case['index']:04d}.json.gz",'rt') as f:r=json.load(f)
    fig,axes=plt.subplots(2,4,figsize=(15,8),layout='constrained')
    for col,p in enumerate(paths):
        log=r['paths'][p];q=log['member_quality'];selected=log['selected_records'];mask=q['nominal_correct_mask'];K=r['common_quota']
        for row,side in enumerate(['source','target']):
            ax=axes[row,col];all_ids=sorted({m[side] for m in selected});good=sorted({m[side] for m,ok in zip(selected,mask) if ok})
            for ids,color,size,label in [(all_ids,'#bdbdbd',12,'all unique'),(good,'#278458',20,'nominal correct')]:
                ids=np.array(ids,dtype=int);ax.scatter((ids%32)*8+3.5,(ids//32)*8+3.5,c=color,s=size,label=label)
            h=q['coverage_nominal_correct'][side]['hull_area_fraction'];rmse=log['evaluation']['rmse_px']
            ax.set_title(f'{p} {side}: unique={len(all_ids)}/{K}\ncorrect hull={h:.3f}; SR RMSE={rmse:.2f}px',fontsize=10);ax.set_xlim(-4,260);ax.set_ylim(260,-4);ax.set_aspect('equal');ax.legend(fontsize=7,loc='lower left');ax.grid(alpha=.15)
    fig.suptitle(f"{case['pair_id']} | E1 success={case['E1_success']}, E2 success={case['E2_success']}\nOne fixed per-image quota; points are coarse member centers, green is nominal G membership",fontsize=12)
    fig.savefig(R/f"coverage_case_{case['index']:04d}.png",dpi=150);plt.close(fig)
print('Quality summary, normalized heatmaps, and',len(cases),'paired cases rendered')

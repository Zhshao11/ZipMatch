"""Render saved diagnostic points as coordinate panels; no source image export."""
import argparse,gzip,json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--logs',required=True);ap.add_argument('--summary',required=True);ap.add_argument('--output',required=True)
    a=ap.parse_args();root=Path(a.logs);summary=Path(a.summary);out=Path(a.output);out.mkdir(parents=True,exist_ok=False)
    paths=['A1','B','B_diag_member_selection','B_diag_candidate_selection','B_diag_candidate_and_member']
    names=['A1: identity','B: production','GT diagnostic: member selection','GT diagnostic: candidate selection','GT diagnostic: candidate + member']
    for case in json.loads((summary/'cases.json').read_text()):
        with gzip.open(root/'pairs'/f"{case['index']:04d}.json.gz",'rt') as f:r=json.load(f)
        fig,axes=plt.subplots(2,3,figsize=(16,9),constrained_layout=True)
        for name,title,ax in zip(paths,names,axes.flat):
            log=r['paths'][name] if name in r['paths'] else r['gt_assisted'][name]
            points=[p for p in log['points'] if p['valid']]
            if points:
                source=np.asarray([p['source'] for p in points]);target=np.asarray([p['target'] for p in points]);matrix=np.asarray(r['A_forward'])
                truth=source@matrix[:,:2].T+matrix[:,2];err=np.asarray([p['after_px'] for p in points]);color=np.where(err<3,'#00804a',np.where(err<5,'#d17d00','#bb3030'))
                ax.scatter(target[:,0],target[:,1],c=color,s=10,alpha=.65)
                ids=np.linspace(0,len(points)-1,min(35,len(points)),dtype=int)
                for i in ids:ax.plot([target[i,0],truth[i,0]],[target[i,1],truth[i,1]],color=color[i],alpha=.6,lw=.65)
                ax.scatter(truth[ids,0],truth[ids,1],marker='+',c='#222222',s=20,lw=.6,label='GT projection (selected points)')
                ax.legend(loc='lower left',fontsize=7)
            e=log['evaluation'];rmse='failed' if e['rmse_px'] is None else f"{e['rmse_px']:.2f}px"
            ax.set_title(f"{title}\nn={len(points)}, GT residual<3={log['geometry']['gt_residual_inliers3']}; registration RMSE={rmse}",fontsize=10)
            ax.set_xlim(-5,260);ax.set_ylim(260,-5);ax.set_aspect('equal');ax.set_xlabel('SAR x (pixels)');ax.set_ylabel('SAR y (pixels)');ax.grid(alpha=.15)
        ax=axes.flat[-1];s=r['paths']['B']['stage_counts'];values=[s[k] for k in ['G','H1','H2','H3','H4']]
        ax.bar(['G','H1','H2','H3','H4'],values,color=['#aaaaaa','#5187b1','#5187b1','#e5a448','#548d58'])
        for i,v in enumerate(values):ax.text(i,v+max(values)*.015,str(v),ha='center',fontsize=10)
        ax.set_ylim(0,max(values)*1.16);ax.set_title('Unique nominal grid pairs; not SR upper bounds',fontsize=10);ax.set_ylabel('count')
        fig.suptitle(f"{case['pair_id']}  |  {case['label']}\nDots: predicted target; +: nominal GT projection; lines: continuous residual. Green <3px, amber 3-5px, red >=5px.",fontsize=12)
        fig.savefig(out/case['filename'],dpi=150);plt.close(fig)
    print('Rendered',len(json.loads((summary/'cases.json').read_text())),'coordinate diagnostic cases')

if __name__=='__main__':main()

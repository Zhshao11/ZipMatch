"""Offline-only original-score edge and geometry audits. No selection calls GT."""
from collections import defaultdict,Counter
import math
import numpy as np
import cv2
from .member_score_diagnosis import require,domain_key,set_transition
from .b_loss_offline import grid_xy,residuals


def rank_edges(edges):
    """Competition ranks = 1+#strictly larger; stable ranks add lower-ID ties."""
    rows=defaultdict(list);columns=defaultdict(list);domains=defaultdict(list)
    for r in edges:rows[(domain_key(r),r['source'])].append(r);columns[(domain_key(r),r['target'])].append(r);domains[domain_key(r)].append(r)
    result=[]
    for r in sorted(edges,key=lambda r:(r['source'],r['target'])):
        row=rows[(domain_key(r),r['source'])];column=columns[(domain_key(r),r['target'])];s=r['score']
        row_comp=[x['score'] for x in row if x['target']!=r['target']];col_comp=[x['score'] for x in column if x['source']!=r['source']]
        sr=1+sum(x['score']>s or (x['score']==s and x['target']<r['target']) for x in row)
        sc=1+sum(x['score']>s or (x['score']==s and x['source']<r['source']) for x in column)
        result.append(dict(source=r['source'],target=r['target'],domain=r['domain'],representative_source=r['representative_source'],representative_target=r['representative_target'],association=r['association'],score=s,
            row_rank_strict=1+sum(x['score']>s for x in row),column_rank_strict=1+sum(x['score']>s for x in column),row_rank_stable=sr,column_rank_stable=sc,
            raw_local_mutual=sr==1 and sc==1,row_competitor_max=max(row_comp) if row_comp else None,column_competitor_max=max(col_comp) if col_comp else None,
            score_minus_row_competitor_max=s-max(row_comp) if row_comp else None,score_minus_column_competitor_max=s-max(col_comp) if col_comp else None,
            row_best_score_minus_score=max(x['score'] for x in row)-s,column_best_score_minus_score=max(x['score'] for x in column)-s,
            row_best_tie_count=sum(x['score']==max(y['score'] for y in row) for x in row),column_best_tie_count=sum(x['score']==max(y['score'] for y in column) for x in column)))
    return result


def gt_status(source_xy,matrix,history):
    p=np.asarray(source_xy,dtype=float);m=np.asarray(matrix,dtype=np.float32).astype(float)
    projected=p@m[:,:2].T+m[:,2]
    if not np.isfinite(projected).all():return 'nonfinite_GT_projection',projected.tolist()
    if (projected<0).any() or (projected>255).any():return 'GT_outside_FOV',projected.tolist()
    cell=np.floor((projected+.5)/8).astype(int);v=int(cell[1]*32+cell[0])
    if not 0<=v<1024:return 'GT_quantization_outside_grid',projected.tolist()
    if not history['support_maps'][1]['original_valid'][v]:return 'GT_target_coarse_region_invalid',projected.tolist()
    return 'GT_evaluable',projected.tolist()


def occupancy(points):
    p=np.asarray(points,dtype=float).reshape(-1,2)
    if not len(p):return dict(count=0,grid_hist=[0]*16,occupied=0,entropy=None,normalized_entropy=None,HHI=None,max_cell_fraction=None)
    c=np.clip((p/255*4).astype(int),0,3);hist=np.bincount(c[:,1]*4+c[:,0],minlength=16);prob=hist/hist.sum();nonzero=prob[prob>0];entropy=float(-(nonzero*np.log(nonzero)).sum())
    return dict(count=len(p),grid_hist=hist.tolist(),occupied=int((hist>0).sum()),entropy=entropy,normalized_entropy=entropy/math.log(16),HHI=float(np.square(prob).sum()),max_cell_fraction=float(prob.max()))


def edge_and_domain_audit(edges,solution_audit,method_logs,history):
    ranked=rank_edges(edges);matrix=history['A_forward'];G=set(map(tuple,history['G']));selected={name:{(r['source'],r['target']) for r in rows} for name,rows in solution_audit['solutions'].items()}
    post={name:{(p['source_id'],p['target_id']):p for p in log['points']} for name,log in method_logs.items()}
    # Verify cached historical ranks only after defining stable tie convention.
    historical={(e['source'],e['target']):e for e in history['paths']['B']['member_comparison_edges']}
    result=[];domains=defaultdict(list)
    for r in ranked:
        key=(r['source'],r['target']);old=historical[key]
        require(r['row_rank_stable']==old['row_rank'] and r['column_rank_stable']==old['column_rank'],'Historical member ranking differs')
        source=grid_xy([r['source']])[0];target=grid_xy([r['target']])[0];before=float(residuals([source],[target],matrix)[0]);status,projected=gt_status(source,matrix,history)
        values={}
        for name in method_logs:
            p=post[name].get(key)
            values[name]=None if p is None else dict(valid=p['valid'],target=p['target'],after_px=p['after_px'],GT5_existing_residual_only=bool(p['after_px']<5) if np.isfinite(p['after_px']) else None,
                GT5_evaluable=bool(p['after_px']<5) if status=='GT_evaluable' and p['valid'] else None)
        r.update(source_xy=source.tolist(),target_xy=target.tolist(),GT_projection=projected,GT_status=status,coarse_GT_residual_px=before,
                 coarse_GT5_diagnostic=bool(before<5) if status=='GT_evaluable' else None,nominal_G_member=key in G,
                 selected_by={name:key in members for name,members in selected.items()},original_B_selected=key in selected['B'],post_by_method=values)
        result.append(r);domains[domain_key(r)].append(r)
    replacements={}
    for before,after in [('B','D'),('B','G'),('D','G')]:
        transition=set_transition(solution_audit['solutions'][before],solution_audit['solutions'][after]);per_domain=[]
        for d,rows in sorted(domains.items()):
            keys={(r['source'],r['target']) for r in rows}
            per_domain.append(dict(source=d[0],target=d[1],**{k:len(keys&set(map(tuple,v))) for k,v in transition.items()}))
        replacements[before+'->'+after]=dict(**transition,by_domain=per_domain)
    by_method={}
    for name,log in method_logs.items():
        points=[p for p in log['points'] if p['valid']];correct=[p for p in points if p['after_px']<5]
        method=dict(entered=len(log['points']),post_valid=len(points),post_invalid=len(log['points'])-len(points),
            correct_GT5_existing=len(correct),correct_GT3_existing=sum(p['after_px']<3 for p in points),
            GT_projection_status_counts=dict(Counter(gt_status(p['source'],matrix,history)[0] for p in points)),
            correct_GT5_evaluable=sum(p['after_px']<5 and gt_status(p['source'],matrix,history)[0]=='GT_evaluable' for p in points),
            all_source_occupancy=occupancy([p['source'] for p in points]),all_target_occupancy=occupancy([p['target'] for p in points]),
            correct_source_occupancy=occupancy([p['source'] for p in correct]),correct_target_occupancy=occupancy([p['target'] for p in correct]))
        by_method[name]=method
    domain_audit=[]
    for d,rows in sorted(domains.items()):
        entry=next(dict(x) for x in solution_audit['domain_audit'] if (x['source'],x['target'])==d);entry['source_anchor']=(np.mean([r['source_xy'] for r in rows],axis=0)).tolist();entry['target_anchor']=(np.mean([r['target_xy'] for r in rows],axis=0)).tolist()
        entry['GT_projection_status_counts']=dict(Counter(r['GT_status'] for r in rows))
        for name in method_logs:
            chosen=[r for r in rows if r['selected_by'][name]];points=[r['post_by_method'][name] for r in chosen];valid=[p for p in points if p and p['valid']]
            entry[name+'_quality']=dict(selected=len(chosen),valid=len(valid),GT5_existing=sum(p['after_px']<5 for p in valid),GT3_existing=sum(p['after_px']<3 for p in valid),
                GT5_evaluable=sum(r['GT_status']=='GT_evaluable' and r['post_by_method'][name] and r['post_by_method'][name]['valid'] and r['post_by_method'][name]['after_px']<5 for r in chosen),
                mean_coarse_residual=float(np.mean([r['coarse_GT_residual_px'] for r in chosen])) if chosen else None,
                mean_refined_residual=float(np.mean([p['after_px'] for p in valid])) if valid else None)
        # Full-candidate coarse labels only: never synthesize refined GT5 labels.
        good=[r for r in rows if r['GT_status']=='GT_evaluable' and r['coarse_GT_residual_px']<5]
        bad=[r for r in rows if r['GT_status']=='GT_evaluable' and r['coarse_GT_residual_px']>=5]
        strict_wrong=sum(b['score']>g['score'] for b in bad for g in good);equal_wrong=sum(b['score']==g['score'] for b in bad for g in good)
        row_strict=sum(b['score']>g['score'] and b['source']==g['source'] for b in bad for g in good);col_strict=sum(b['score']>g['score'] and b['target']==g['target'] for b in bad for g in good)
        entry.update(coarse_good_count=len(good),coarse_bad_count=len(bad),coarse_good_bad_comparisons=len(good)*len(bad),coarse_wrong_strict_higher_pairs=strict_wrong,coarse_wrong_equal_pairs=equal_wrong,
                     coarse_wrong_strict_higher_same_row_pairs=row_strict,coarse_wrong_strict_higher_same_column_pairs=col_strict)
        domain_audit.append(entry)
    return dict(edges=result,domains=domain_audit,replacements=replacements,methods=by_method)

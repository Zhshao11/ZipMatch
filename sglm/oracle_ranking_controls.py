"""Fixed-edge ranking controls and offline pre-refinement member-quality audit.

E1 reads truth explicitly. E3 is GT-free. Neither is imported by production B.
"""
from collections import Counter
import numpy as np
from .b_loss_offline import residuals,grid_xy,point_stats
from .b_loss_diagnosis import pair_set,ratio
from .diagnostics import coverage


def unique_eligible_edges(edges):
    """Stable unique original member pairs, keep best original score/provenance."""
    result={}
    for r in sorted(edges,key=lambda r:(-r['score'],r['source'],r['target'],r['representative_source'],r['representative_target'],r['association'])):
        if r['allowed'] and np.isfinite(r['score']):result.setdefault((r['source'],r['target']),r)
    return list(result.values())


def gt_rank_without_uniqueness(edges,matrix,quota):
    """E1: same exact GT ranking as E2; allow endpoint reuse, never repeat an edge."""
    usable=unique_eligible_edges(edges)
    if not usable or quota==0:return []
    errors=residuals(grid_xy([r['source'] for r in usable]),grid_xy([r['target'] for r in usable]),matrix)
    order=sorted(range(len(usable)),key=lambda i:(float(errors[i]),-usable[i]['score'],usable[i]['source'],usable[i]['target'],usable[i]['representative_source'],usable[i]['representative_target']))
    selected=[usable[i] for i in order[:quota]]
    return sorted(selected,key=lambda r:(r['source'],r['target']))


def descriptor_rank_greedy(edges,quota):
    """E3: similarity descending, original IDs for ties; greedy one-to-one."""
    usable=sorted(unique_eligible_edges(edges),key=lambda r:(-r['score'],r['source'],r['target'],r['representative_source'],r['representative_target']))
    selected=[];source=set();target=set()
    for r in usable:
        if len(selected)>=quota:break
        if r['source'] in source or r['target'] in target:continue
        source.add(r['source']);target.add(r['target']);selected.append(r)
    return sorted(selected,key=lambda r:(r['source'],r['target']))


def endpoint_coverage(records,mask=None):
    if mask is None:mask=np.ones(len(records),dtype=bool)
    result={}
    for name,key in [('source','source'),('target','target')]:
        ids=sorted({r[key] for r,ok in zip(records,mask) if ok})
        result[name]=coverage(grid_xy(ids))
    return result


def member_quality(records,G,matrix,covered_G):
    """Unique member-pair purity/recall; unique endpoints for spatial coverage.

    All selection metrics are BEFORE frozen LocalCorrelation. No SR threshold is
    used to define nominal G. Empty denominator => None.
    """
    pairs=pair_set(records);G=set(G);correct=G&pairs;covered_G=set(covered_G)
    assert len(pairs)==len(records),'Exact duplicate edges are not allowed in E1 either'
    source=[r['source'] for r in records];target=[r['target'] for r in records]
    sx,tx=grid_xy(source),grid_xy(target);errors=residuals(sx,tx,matrix)
    nominal=np.array([(r['source'],r['target']) in G for r in records],dtype=bool)
    correct_residual=errors[nominal]
    def repetitions(ids):
        c=Counter(ids)
        return dict(unique_count=len(c),reused_endpoint_count=sum(n>1 for n in c.values()),
                    reuse_slots=len(ids)-len(c),reuse_slot_fraction=ratio(len(ids)-len(c),len(ids)),
                    max_multiplicity=max(c.values(),default=0),multiplicity_hist=dict(Counter(c.values())))
    return dict(selected_pairs=len(records),unique_pairs=len(pairs),nominal_correct_pairs=len(correct),
                G=len(G),covered_G=len(covered_G),nominal_purity=ratio(len(correct),len(pairs)),
                nominal_recall_global=ratio(len(correct),len(G)),nominal_recall_within_S2=ratio(len(correct),len(covered_G)),
                source_reuse=repetitions(source),target_reuse=repetitions(target),
                coverage_all=endpoint_coverage(records),coverage_nominal_correct=endpoint_coverage(records,nominal),
                coverage_coarse_GT3=endpoint_coverage(records,errors<3),coverage_coarse_GT5=endpoint_coverage(records,errors<5),
                coarse_error_all=point_stats(errors),coarse_error_nominal_correct=point_stats(correct_residual),
                coarse_error_values_px=errors.tolist(),nominal_correct_mask=nominal.tolist())

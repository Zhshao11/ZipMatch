"""EXPLICIT GT-ASSISTED OFFLINE diagnosis. Never imported by production inference.

All GT arrives only here, after normal predictions and fitting. No learned model.
"""
from collections import Counter, defaultdict
import math
import numpy as np
import torch
from .identity import RepresentativeAssociations
from .b_loss_diagnosis import (owner_map, pair_set, stage_sets, stage_counts, ratio,
                              replay_local_selection, to_recovered)
from .m1.recovery import RecoveryConfig, recover_members, select_support_pairs, localize_member_pairs
from .evaluation import estimate_from_correspondences, evaluate_transform
from .diagnostics import coverage


def nominal_grid(packs, matrix):
    """Historical one-target floor relation; exclusive exclusion reasons."""
    po, ps = packs
    assert po.representation.original_feature_reference.coarse_coordinates.feature_hw == (32,32)
    assert ps.representation.original_feature_reference.coarse_coordinates.feature_hw == (32,32)
    matrix = np.asarray(matrix, dtype=np.float32)  # exact historical dataset matrix
    ids = np.arange(1024)
    xy = np.stack([ids%32,ids//32],-1)*8+3.5
    projected = xy@matrix[:,:2].T+matrix[:,2]
    source_valid=po.original_valid[0].cpu().numpy();target_valid=ps.original_valid[0].cpu().numpy()
    counts=Counter();G=[];projections={}
    for u,p in enumerate(projected):
        if not source_valid[u]:counts['source_invalid']+=1;continue
        if not np.isfinite(p).all():counts['nonfinite_ambiguous']+=1;continue
        if (p<0).any() or (p>255).any():counts['outside_fov']+=1;continue
        cell=np.floor((p+.5)/8).astype(int)
        if (cell<0).any() or (cell>=32).any():counts['outside_quantized_grid']+=1;continue
        v=int(cell[1]*32+cell[0])
        if not target_valid[v]:counts['target_invalid']+=1;continue
        G.append((u,v));projections[u]=p.tolist()
    counts['included']=len(G)
    assert sum(counts.values())==1024 and len(set(G))==len(G)
    multiplicity=Counter(v for _,v in G)
    counts['target_cells_with_multiple_sources']=sum(n>1 for n in multiplicity.values())
    counts['excess_source_queries_sharing_target']=sum(n-1 for n in multiplicity.values())
    return set(G),dict(counts),projections


def residuals(source,target,matrix):
    source=np.asarray(source,dtype=np.float64).reshape(-1,2)
    target=np.asarray(target,dtype=np.float64).reshape(-1,2)
    matrix=np.asarray(matrix,dtype=np.float32).astype(np.float64)
    return np.linalg.norm(source@matrix[:,:2].T+matrix[:,2]-target,axis=1)


def grid_xy(ids):
    ids=np.asarray(ids,dtype=np.int64)
    return np.stack([ids%32,ids//32],-1)*8+3.5


def point_stats(values):
    x=np.asarray(values,dtype=float)
    return dict(count=len(x),median_px=float(np.median(x)) if len(x) else None,
                p90_px=float(np.percentile(x,90)) if len(x) else None,
                mean_px=float(x.mean()) if len(x) else None,
                pass3=ratio(int((x<3).sum()),len(x)),pass5=ratio(int((x<5).sum()),len(x)),
                pass3_count=int((x<3).sum()),pass5_count=int((x<5).sum()))


def refinement_stats(before,after,valid,nominal,epsilon=1e-6):
    before=np.asarray(before);after=np.asarray(after);valid=np.asarray(valid,dtype=bool);nominal=np.asarray(nominal,dtype=bool)
    result={}
    for name,mask in [('all_attempted',np.ones(len(before),bool)),('all_valid_output',valid),('nominal_correct_attempted',nominal),('nominal_correct_valid_output',nominal&valid)]:
        v=mask&valid;delta=after[v]-before[v]
        entry=dict(attempted=int(mask.sum()),invalid=int((mask&~valid).sum()),paired_valid=int(v.sum()),
                   improved=int((delta < -epsilon).sum()),worsened=int((delta>epsilon).sum()),unchanged=int((np.abs(delta)<=epsilon).sum()),
                   before=point_stats(before[v]),after=point_stats(after[v]),mean_delta_px=float(delta.mean()) if len(delta) else None)
        strata=[]
        for lo,hi in zip([0,3,5,8,16,32],[3,5,8,16,32,float('inf')]):
            m=v&(before>=lo)&(before<hi);d=after[m]-before[m]
            strata.append(dict(lo_px=lo,hi_px=hi if np.isfinite(hi) else None,count=int(m.sum()),before=point_stats(before[m]),after=point_stats(after[m]),improved=int((d< -epsilon).sum()),worsened=int((d>epsilon).sum())))
        entry['coarse_residual_strata']=strata;result[name]=entry
    return result


def localized_to_log(localized,matrix,G,fit=None):
    def arr(k):return localized[k].float().cpu().numpy()
    source,coarse,target=arr('source'),arr('coarse_target'),arr('target')
    ids=list(zip(localized['source_member_ids'].tolist(),localized['target_member_ids'].tolist()))
    valid=localized['valid'].cpu().numpy()
    before=residuals(source,coarse,matrix);after=residuals(source,target,matrix)
    nominal=np.asarray([p in G for p in ids],dtype=bool)
    pairs=[]
    for i,(u,v) in enumerate(ids):
        pairs.append(dict(source_id=u,target_id=v,source=source[i].tolist(),coarse_target=coarse[i].tolist(),target=target[i].tolist(),
                          source_representative=int(localized['source_representative_ids'][i]),target_representative=int(localized['target_representative_ids'][i]),
                          association=int(localized['association_ids'][i]),member_score=float(localized['member_scores'][i]),
                          representative_probability=float(localized['representative_scores'][i]),valid=bool(valid[i]),nominal_correct=bool(nominal[i]),before_px=float(before[i]),after_px=float(after[i])))
    geo={}
    if fit is not None:
        vi=np.where(valid)[0];ransac=set(fit.get('inlier_indices',[]));mask3=valid&(after<3);mask5=valid&(after<5)
        geo=dict(input_points=int(valid.sum()),gt_residual_inliers3=int(mask3.sum()),gt_residual_inliers5=int(mask5.sum()),
                 gt_residual_inlier_ratio3=ratio(int(mask3.sum()),int(valid.sum())),gt_residual_inlier_ratio5=ratio(int(mask5.sum()),int(valid.sum())),
                 production_ransac_inliers=fit['inliers'],production_ransac_inlier_ratio=ratio(fit['inliers'],int(valid.sum())),
                 ransac_GT3_overlap=sum(after[vi[i]]<3 for i in ransac),
                 source_coverage=coverage(source[valid]),target_coverage=coverage(target[valid]),
                 gt3_source_coverage=coverage(source[mask3]),gt3_target_coverage=coverage(target[mask3]),
                 ransac_source_coverage=coverage(source[vi[list(sorted(ransac))]]) if ransac else coverage([]),
                 fit_status=fit['status'])
    return dict(points=pairs,refinement=refinement_stats(before,after,valid,nominal),geometry=geo)


def summarize_stages(G,owners,a,chosen,replay,localized):
    from .b_loss_diagnosis import domain_set
    S1=domain_set(a);S2=domain_set(a,chosen);S3=pair_set(replay['S3']);S4=pair_set(replay['final'])
    sets,unexpected=stage_sets(G,owners,S1,S2,S3,S4)
    assert not any(unexpected.values()),unexpected
    chain=[pair_set(replay[k]) for k in ['S3','score_kept','conflict_kept','p_kept','final']]
    reasons=['score_or_norm_filter','duplicate_or_conflict','p_budget','f_budget']
    details=[]
    for reason,prev,post in zip(reasons,chain[:-1],chain[1:]):
        details.append(dict(reason=reason,unique_all_pairs_lost=len(prev-post),unique_G_pairs_lost=len((prev-post)&G)))
    counts=stage_counts(sets)
    counts['H5']=sum((int(u),int(v)) in G for u,v,ok in zip(localized['source_member_ids'].tolist(),localized['target_member_ids'].tolist(),localized['valid'].tolist()) if ok)
    record_reasons=Counter(r['reason'] for r in replay['removed'])
    counts.update(S1_unique_domains=len(S1),S2_unique_domains=len(S2),S3_records=len(replay['S3']),S3_unique_pairs=len(S3),S4_unique_pairs=len(S4),S3_S4_unique_losses=details,
                  removed_record_counts=dict(record_reasons),unexpected=unexpected,
                  duplicate_records_removed=record_reasons['duplicate_record'],
                  duplicate_unique_correct_loss=0)  # duplicates never remove the final unique pair alone
    return counts,sets


def domain_correspondences(G,owners):
    d=defaultdict(set)
    for u,v in G:d[(int(owners[0][u]),int(owners[1][v]))].add((u,v))
    return d


def greedy_candidate_diagnosis(domain_G,packs,matrix,domain_cap,comparison_cap):
    """GT-assisted greedy coverage, two-sided one-domain constraints, not optimum."""
    lo,ls=[p.sizes[0].cpu().tolist() for p in packs]
    candidates=[]
    for (a,b),pairs in domain_G.items():
        rr=residuals(grid_xy([p[0] for p in pairs]),grid_xy([p[1] for p in pairs]),matrix)
        candidates.append((a,b,len(pairs),float(rr.mean()),lo[a]*ls[b]))
    candidates.sort(key=lambda x:(-x[2],x[3],x[0],x[1]))
    used_o,used_s=set(),set();selected=[];cost=0;reasons=Counter()
    for a,b,n,error,c in candidates:
        if a in used_o or b in used_s:reasons['representative_conflict']+=1;continue
        if len(selected)>=domain_cap:reasons['actual_E_cap']+=1;continue
        if cost+c>comparison_cap:reasons['actual_C_cap']+=1;continue
        selected.append((a,b));cost+=c;used_o.add(a);used_s.add(b)
    return selected,dict(domains=len(selected),comparisons=cost,unselected_reasons=dict(reasons),available_correct_domains=len(candidates))


def greedy_member_diagnosis(edges,matrix,cap):
    usable=[r for r in edges if r['allowed'] and np.isfinite(r['score'])]
    if usable:
        rr=residuals(grid_xy([r['source'] for r in usable]),grid_xy([r['target'] for r in usable]),matrix)
        order=sorted(range(len(usable)),key=lambda i:(float(rr[i]),-usable[i]['score'],usable[i]['source'],usable[i]['target'],usable[i]['representative_source'],usable[i]['representative_target']))
    else:order=[]
    used_o,used_s=set(),set();kept=[]
    for i in order:
        r=usable[i]
        if len(kept)>=cap:break
        if r['source'] in used_o or r['target'] in used_s:continue
        used_o.add(r['source']);used_s.add(r['target']);kept.append(r)
    return sorted(kept,key=lambda r:(r['source'],r['target']))


def make_associations(domains,correlation,device):
    source=torch.tensor([a for a,b in domains],dtype=torch.long,device=device)
    target=torch.tensor([b for a,b in domains],dtype=torch.long,device=device)
    probs=correlation['row_logits'][0].float().softmax(-1)
    scores=probs[source,target]
    return RepresentativeAssociations(0,source,target,scores,torch.ones(len(domains),dtype=torch.bool,device=device),torch.arange(len(domains),device=device))


@torch.inference_mode()
def run_auxiliary(name,packs,normal_replay,captured,model,cfg,matrix,G,probes,truth,domain_G):
    """Only this function can use GT to replace decisions, all outputs labelled."""
    original_recovered=captured['recover_members'];point_cap=len(original_recovered.source_ids)
    actual_domains=len(normal_replay['domains']);actual_comparisons=len(normal_replay['all_edges'])
    if name=='B_diag_member_selection':
        replay=normal_replay;candidate_audit=dict(domains=actual_domains,comparisons=actual_comparisons,fixed_production_S2=True)
    else:
        domains,candidate_audit=greedy_candidate_diagnosis(domain_G,packs,matrix,actual_domains,actual_comparisons)
        a=make_associations(domains,captured['correlate_representations'],original_recovered.source_ids.device)
        limits=RecoveryConfig(e_max=actual_domains,c_max=actual_comparisons,p_max=min(point_cap,1024),f_max=min(point_cap,1024))
        selected=select_support_pairs(*packs,a,limits)
        assert len(selected[0])==len(domains)
        replay=replay_local_selection(packs,a,selected[0],limits)
        recovered=recover_members(*packs,a,limits,selected=selected)
        from .b_loss_diagnosis import assert_replay_equal
        assert_replay_equal(replay,recovered)
    if name in ['B_diag_member_selection','B_diag_candidate_and_member']:
        records=greedy_member_diagnosis(replay['all_edges'],matrix,point_cap)
        recovered=to_recovered(records,replay['domains'],original_recovered.source_ids.device)
    else:records=replay['final']
    assert len(records)<=point_cap and len(replay['domains'])<=actual_domains and len(replay['all_edges'])<=actual_comparisons
    assert len({r['source'] for r in records})==len(records)==len({r['target'] for r in records})
    localized=localize_member_pairs(model.matcher.local,*packs,recovered)
    valid=localized['valid'];xy=[localized[k][valid].float().cpu().numpy() for k in ['source','target','member_scores']]
    fit=estimate_from_correspondences(*xy,cfg['evaluation'],seed=cfg['seed'],include_inlier_indices=True)
    ev=evaluate_transform(fit['matrix'],probes,truth,cfg['evaluation']['success_thresholds_px'],status=fit['status'])
    log=localized_to_log(localized,matrix,G,fit)
    support=set().union(*(domain_G.get((d['source'],d['target']),set()) for d in replay['domains'])) if replay['domains'] else set()
    selected_pairs=pair_set(records);h4=G&selected_pairs
    log.update(name=name,gt_assisted=True,estimation=fit,evaluation=ev,candidates=replay['domains'],selected_records=records,member_comparison_edges=replay['all_edges'],
               nominal=dict(G=len(G),H2=len(support),H4=len(h4),unable_to_recover_within_selected_support=len(support-h4),outside_selected_support=len(G-support)),
               budget_audit=dict(normal_actual_domains=actual_domains,normal_actual_comparisons=actual_comparisons,normal_actual_refinement_points=point_cap,
                                 domains=len(replay['domains']),comparisons=len(replay['all_edges']),refinement_points=len(records),
                                 unique_source_domains=len({d['source'] for d in replay['domains']}),unique_target_domains=len({d['target'] for d in replay['domains']}),
                                 passed=True,candidate_selection=candidate_audit))
    return log


def coherence(pack):
    f=pack.representation.original_feature_reference.descriptors[0].float().cpu().numpy()
    result=[]
    for ids,mask in zip(pack.members[0].cpu().numpy(),pack.member_valid[0].cpu().numpy()):
        x=f[ids[mask]];norm=np.linalg.norm(x,axis=-1,keepdims=True);x=x/np.maximum(norm,1e-8)
        if len(x)<2:result.append(None)
        else:result.append(float(((x@x.T).sum()-np.square(x).sum())/(len(x)*(len(x)-1))))
    return result


def mechanisms(G,sets,packs,captured,replay,matrix,projections,cfg):
    """GT-domain local ranks are offline probes, not production candidate expansion."""
    owners=[owner_map(p) for p in packs];domain_G=domain_correspondences(G,owners)
    correlation=captured['correlate_representations'];raw=correlation['coarse_correlation'][0].float().cpu().numpy()
    probabilities=correlation['row_logits'][0].float().softmax(-1).cpu().numpy()
    reverse=correlation['reverse_logits'][0].argmax(-1).cpu().numpy();forward=probabilities.argmax(-1)
    valid_target=packs[1].representation.representative_valid_mask[0].cpu().numpy()
    coh=[coherence(p) for p in packs];sizes=[p.sizes[0].cpu().tolist() for p in packs]
    gt_domains=sorted(domain_G)
    a=make_associations(gt_domains,correlation,packs[0].members.device)
    chosen=torch.arange(len(gt_domains),device=packs[0].members.device)
    diagnostic_replay=replay_local_selection(packs,a,chosen,cfg)
    ranks={(r['source'],r['target']):(r['row_rank'],r['column_rank']) for r in diagnostic_replay['all_edges']}
    fanout=defaultdict(set)
    for a,b in gt_domains:fanout[a].add(b)
    details=[];rs=raw.shape[1];valid_ids=np.where(valid_target)[0]
    for u,v in sorted(G):
        a,b=int(owners[0][u]),int(owners[1][v]);projected=np.asarray(projections[u])
        modulo=(projected+.5)%16;boundary=float(np.minimum(modulo,16-modulo).min())
        rank=1+sum((raw[a,j]>raw[a,b]) or (raw[a,j]==raw[a,b] and j<b) for j in valid_ids)
        prob_rank=1+sum((probabilities[a,j]>probabilities[a,b]) or (probabilities[a,j]==probabilities[a,b] and j<b) for j in range(rs+1) if j==rs or valid_target[j])
        if forward[a]==rs:reason='forward_no_match'
        elif forward[a]!=b:reason='other_forward_top1'
        elif probabilities[a,b]<.01:reason='winner_below_probability_threshold'
        elif reverse[b]!=a:reason='reverse_not_mutual'
        else:reason='production_decoded'
        rr,cr=ranks[(u,v)]
        details.append(dict(source=u,target=v,source_domain=a,target_domain=b,H=[(u,v) in s for s in sets[1:]],
                            representative_raw_rank=int(rank),representative_probability_rank_with_no_match=int(prob_rank),
                            correct_domain_probability=float(probabilities[a,b]),forward_winner=int(forward[a]),reverse_winner=int(reverse[b]),
                            correct_probability_pass=bool(probabilities[a,b]>=.01),rejection=reason,
                            local_correct_target_rank=rr,local_correct_source_rank=cr,local_mutual_correct=rr==1 and cr==1,
                            source_coherence=coh[0][a],target_coherence=coh[1][b],target_bucket_boundary_distance_px=boundary,
                            source_size=sizes[0][a],target_size=sizes[1][b],source_domain_target_count=len(fanout[a]),
                            coarse_nominal_residual_px=float(residuals(grid_xy([u]),grid_xy([v]),matrix)[0])))
    return details,dict(source_domains_with_G=len(fanout),source_domains_with_multiple_target_domains=sum(len(b)>1 for b in fanout.values()),
                        source_domain_target_count_hist=dict(Counter(len(b) for b in fanout.values())),
                        correct_domain_unique_count=len(domain_G),rejection_by_unique_domain=dict(Counter(next(r['rejection'] for r in details if r['source_domain']==a and r['target_domain']==b) for a,b in gt_domains)),
                        raw_rank_scope='descending original representative dot product among valid target domains, ties target ID; probability rank includes no-match',
                        local_rank_scope='exact autocast member bmm over each G-containing domain, including unselected domains ONLY as offline mechanism probe'),domain_G


def trace_A1_usable(a1_log,b_log,replay,sets,owners,threshold):
    s1={(d['source'],d['target']) for d in b_log['S1_domains']};s2={(d['source'],d['target']) for d in replay['domains']}
    s3=pair_set(replay['S3']);s4=pair_set(replay['final']);bpoints={(r['source_id'],r['target_id']):r for r in b_log['points']}
    rows=[]
    for r in a1_log['points']:
        if not r['valid'] or not r['after_px']<threshold:continue
        pair=(r['source_id'],r['target_id']);domain=(int(owners[0][pair[0]]),int(owners[1][pair[1]]))
        if domain not in s1:reason='support_not_decoded'
        elif domain not in s2:reason='support_budget_removed'
        elif pair not in s3:reason='local_mutual_removed'
        elif pair not in s4:reason='score_conflict_PF_removed'
        elif pair not in bpoints or not bpoints[pair]['valid']:reason='localization_invalid'
        elif bpoints[pair]['after_px']>=threshold and bpoints[pair]['after_px']>bpoints[pair]['before_px']+1e-6:reason='retained_refinement_worsened_beyond_threshold'
        elif bpoints[pair]['after_px']>=threshold:reason='retained_but_residual_above_threshold'
        elif b_log['evaluation']['success'][str(threshold)]:reason='retained_geometry_success'
        else:reason='retained_geometry_not_success'
        br=bpoints.get(pair)
        rows.append(dict(source=pair[0],target=pair[1],A1_before_px=r['before_px'],A1_after_px=r['after_px'],
                         B_before_px=br['before_px'] if br else None,B_after_px=br['after_px'] if br else None,
                         reason=reason,retained_in_B=pair in s4,threshold_px=threshold,
                         residuals_exact_if_retained=(r['before_px']==br['before_px'] and r['after_px']==br['after_px']) if br else None))
    return rows

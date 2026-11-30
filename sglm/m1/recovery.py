"""Bounded support recovery and shared frozen LocalCorrelation adaptation.

No semantics, new learned modules, GT inputs or changes to old training guards.
"""
from dataclasses import dataclass,field
import time
import torch
from .minimal_bucket import PackedRepresentation

@dataclass(frozen=True)
class RecoveryConfig:
    e_max:int=1024
    c_max:int=16384
    p_max:int=1024
    f_max:int=1024
    k_rep:int=1
    minimum_member_similarity:float=0.0  # same nonnegative filter as the frozen solver
    def __post_init__(self):
        if any(type(x)!=int or x<0 for x in [self.e_max,self.c_max,self.p_max,self.f_max]):raise ValueError('Recovery budgets must be nonnegative integers')
        if self.k_rep!=1:raise NotImplementedError('Only existing one-candidate representative decoding is certified')
        if self.minimum_member_similarity!=0.:raise ValueError('No new member threshold tuning; frozen nonnegative score rule is fixed')

@dataclass
class RecoveredMemberPairs:
    source_ids:torch.Tensor
    target_ids:torch.Tensor
    representative_source_ids:torch.Tensor
    representative_target_ids:torch.Tensor
    representative_scores:torch.Tensor
    member_scores:torch.Tensor
    association_ids:torch.Tensor
    diagnostics:dict
    stage_ms:dict=field(default_factory=dict)


def stable_priority(primary,*ids):
    order=torch.arange(len(primary),device=primary.device)
    for x in reversed(ids):order=order[torch.argsort(x[order],stable=True)]
    return order[torch.argsort(primary[order],descending=True,stable=True)]


def select_support_pairs(optical:PackedRepresentation,sar:PackedRepresentation,a,cfg,check_mode='normal'):
    optical.validate(check_mode);sar.validate(check_mode)
    ro,rs=optical.representation,sar.representation;b=a.batch_index
    if not 0<=b<len(ro.representative_features) or not 0<=b<len(rs.representative_features):raise ValueError('Association batch out of range')
    count=len(a.source_ids)
    if any(x.shape!=(count,) for x in [a.target_ids,a.scores,a.valid_mask,a.association_ids]):raise ValueError('Association lengths mismatch')
    if a.valid_mask.dtype!=torch.bool or any(x.dtype!=torch.long for x in [a.source_ids,a.target_ids,a.association_ids]):raise ValueError('Invalid association ID/mask dtype')
    if any(x.device!=ro.representative_features.device for x in [a.source_ids,a.target_ids,a.scores,a.valid_mask,a.association_ids]):raise ValueError('Association device mismatch')
    for ids,r in [(a.source_ids,ro.budget),(a.target_ids,rs.budget)]:
        if bool(((ids<0)|(ids>=r)).any()):raise ValueError('Representative ID out of range')
    valid=a.valid_mask&ro.representative_valid_mask[b,a.source_ids]&rs.representative_valid_mask[b,a.target_ids]&torch.isfinite(a.scores)
    order=stable_priority(a.scores,a.source_ids,a.target_ids,a.association_ids)
    # One candidate PER SOURCE REPRESENTATIVE; NOT one member pair per domain.
    cpu=order.cpu().tolist();sv=a.source_ids.cpu().tolist();tv=a.target_ids.cpu().tolist();good=valid.cpu().tolist();association_ids=a.association_ids.cpu().tolist()
    lo=optical.sizes[b].cpu().tolist();ls=sar.sizes[b].cpu().tolist()
    chosen=[];seen=set();comparisons=0;eligible_cost=0
    diag=dict(raw_support_candidates=count,invalid_support_candidates=int((~valid).sum()),k_rep_truncated=0,e_max_truncated=0,c_max_truncated=0,
        empty_support_domains=0,support_candidates_after_k=0,support_candidates_admitted=0,potential_member_comparisons_before_budget=0,
        admitted_member_comparisons=0,actual_local_correlation_elements=0)
    for i in cpu:
        if not good[i]:continue
        if sv[i] in seen:diag['k_rep_truncated']+=1;continue
        seen.add(sv[i]);diag['support_candidates_after_k']+=1
        cost=lo[sv[i]]*ls[tv[i]];eligible_cost+=cost
        if not cost:diag['empty_support_domains']+=1;continue
        if len(chosen)>=cfg.e_max:diag['e_max_truncated']+=1;continue
        if comparisons+cost>cfg.c_max:diag['c_max_truncated']+=1;continue  # whole support accepted/rejected
        chosen.append(i);comparisons+=cost
    diag.update(support_candidates_admitted=len(chosen),potential_member_comparisons_before_budget=eligible_cost,
        admitted_member_comparisons=comparisons)
    # Canonical source-representative order, preserving original A0 row order in A1.
    chosen.sort(key=lambda i:(sv[i],tv[i],association_ids[i]))
    return torch.tensor(chosen,dtype=torch.long,device=a.source_ids.device),diag


def recover_members(optical,sar,a,cfg=RecoveryConfig(),check_mode='normal',selected=None,profile=False):
    chosen,diag=select_support_pairs(optical,sar,a,cfg,check_mode) if selected is None else selected
    b=a.batch_index;device=a.source_ids.device
    times={}
    def clock():
        if profile and device.type=='cuda':torch.cuda.synchronize(device)
        return time.perf_counter()
    begin=clock()
    def empty():
        ids=torch.empty(0,dtype=torch.long,device=device);scores=torch.empty(0,device=device)
        return RecoveredMemberPairs(ids,ids,ids,ids,scores,scores,ids,diag,times)
    diag.update(member_candidates_before_filter=0,member_candidates_after_local_mutual=0,negative_or_zero_norm_rejected=0,
        duplicate_pairs_removed=0,source_or_target_conflicts_removed=0,p_max_truncated=0,f_max_truncated=0,enter_refinement=0)
    if not len(chosen):return empty()
    oi=a.source_ids[chosen];si=a.target_ids[chosen]
    om=optical.members[b,oi];sm=sar.members[b,si];ov=optical.member_valid[b,oi];sv=sar.member_valid[b,si]
    fo=optical.representation.original_feature_reference.descriptors[b];fs=sar.representation.original_feature_reference.descriptors[b]
    # Packed matrices up to 4x4; valid prefixes, not a full image correlation.
    # Group by exact support sizes so padded elements are NEVER charged/computed.
    pairs=[];sizes_o=ov.sum(-1);sizes_s=sv.sum(-1)
    for no in range(1,om.shape[1]+1):
        for ns in range(1,sm.shape[1]+1):
            domain_ids=torch.where((sizes_o==no)&(sizes_s==ns))[0]
            if not len(domain_ids):continue
            source_ids=om[domain_ids][ov[domain_ids]].reshape(-1,no)
            target_ids=sm[domain_ids][sv[domain_ids]].reshape(-1,ns)
            q=fo[source_ids].float();k=fs[target_ids].float()
            local=torch.bmm(q,k.transpose(1,2))  # SAME raw normalized-descriptor dot similarity
            diag['actual_local_correlation_elements']+=local.numel()
            rows=local.argmax(-1);cols=local.argmax(-2)
            ii=torch.arange(no,device=device)[None].expand(len(domain_ids),-1)
            score=local.gather(2,rows[:,:,None])[:,:,0]
            keep=(cols.gather(1,rows)==ii)&torch.isfinite(score)
            diag['member_candidates_before_filter']+=keep.numel()
            diag['member_candidates_after_local_mutual']+=int(keep.sum())
            positive=(score>=cfg.minimum_member_similarity)&(q.norm(dim=-1)>1e-8)&(k.norm(dim=-1).gather(1,rows)>1e-8)
            diag['negative_or_zero_norm_rejected']+=int((keep&~positive).sum())
            keep &= positive
            dj=domain_ids[:,None].expand_as(ii)[keep]
            pairs.append((source_ids[keep],target_ids.gather(1,rows)[keep],dj,score[keep]))
    if not pairs:return empty()
    source=torch.cat([p[0] for p in pairs]);target=torch.cat([p[1] for p in pairs]);domain=torch.cat([p[2] for p in pairs]);scores=torch.cat([p[3] for p in pairs])
    if profile:times['support_read_and_member_correlation']=1000*(clock()-begin)
    begin=clock()
    priority=stable_priority(scores,source,target,a.source_ids[chosen[domain]],a.target_ids[chosen[domain]])
    # Explicit unique pair + conflict policy, same for A1/B, no synthetic fillers.
    so=source.cpu().tolist();ta=target.cpu().tolist();kept=[];used_o=set();used_s=set();used_pair=set()
    for i in priority.cpu().tolist():
        if (so[i],ta[i]) in used_pair:diag['duplicate_pairs_removed']+=1;continue
        used_pair.add((so[i],ta[i]))
        if so[i] in used_o or ta[i] in used_s:diag['source_or_target_conflicts_removed']+=1;continue
        used_o.add(so[i]);used_s.add(ta[i]);kept.append(i)
    diag['p_max_truncated']=max(0,len(kept)-cfg.p_max);kept=kept[:cfg.p_max]
    diag['f_max_truncated']=max(0,len(kept)-cfg.f_max);kept=kept[:cfg.f_max]
    # Final canonical member order yields original singleton order for A1.
    kept.sort(key=lambda i:(so[i],ta[i]))
    ids=torch.tensor(kept,dtype=torch.long,device=device);src=source[ids];tgt=target[ids];dom=chosen[domain[ids]]
    diag['enter_refinement']=len(ids)
    assert diag['actual_local_correlation_elements']==diag['admitted_member_comparisons']
    if profile:times['member_pair_selection_and_budget']=1000*(clock()-begin)
    return RecoveredMemberPairs(src,tgt,a.source_ids[dom],a.target_ids[dom],a.scores[dom],scores[ids],a.association_ids[dom],diag,times)


def member_coordinates(reference,member_ids):
    h,w=reference.coarse_coordinates.feature_hw
    if member_ids.dtype!=torch.long or bool(((member_ids<0)|(member_ids>=h*w)).any()):raise ValueError('Original member ID out of range')
    xy=torch.stack([member_ids%w,member_ids//w],-1).float()
    return reference.coarse_coordinates.feature_to_image(xy)


def localize_member_pairs(local_head,optical,sar,recovered,batch_index=0):
    """Shared ID->coordinate->old LocalCorrelation; never representative anchors.

    The existing head assumes stride2 fine features (+/-6px for radius3).
    Other fine strides are explicitly refused; grids can otherwise be non-square.
    """
    refs=[optical.representation.original_feature_reference,sar.representation.original_feature_reference]
    for ref in refs:
        image=ref.fine_coordinates.image_hw;fine=ref.fine_coordinates.feature_hw
        if image!=(fine[0]*2,fine[1]*2):raise ValueError('Frozen local head requires stride2 fine coordinates')
    source=member_coordinates(refs[0],recovered.source_ids);centers=member_coordinates(refs[1],recovered.target_ids)
    result=local_head(refs[0].fine_features[batch_index:batch_index+1],refs[1].fine_features[batch_index:batch_index+1],source,centers,
        refs[0].fine_coordinates.valid_pixel_mask[batch_index:batch_index+1],refs[1].fine_coordinates.valid_pixel_mask[batch_index:batch_index+1])
    valid=result.get('valid',torch.ones(len(source),dtype=torch.bool,device=source.device))
    return dict(source=source,target=result['target'],coarse_target=centers,valid=valid,member_scores=recovered.member_scores,
        representative_scores=recovered.representative_scores,source_member_ids=recovered.source_ids,target_member_ids=recovered.target_ids,
        source_representative_ids=recovered.representative_source_ids,target_representative_ids=recovered.representative_target_ids,
        association_ids=recovered.association_ids)

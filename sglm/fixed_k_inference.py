"""Explicit experimental fixed-K wrapper. Original B remains default/byte-identical.

Compute normal B member recovery ONCE for the per-image K, retain its already
computed local bmm matrices, transfer fixed S2 edges, solve exactly, then enter the
same common refinement. GT/cached K are not accepted in this deployment-equivalent
entry. Context patches are for a sequential research process, not concurrent use.
"""
from contextlib import contextmanager
from unittest.mock import patch
import time
import math
import torch
from .m1 import minimal_pipeline as pipeline
from .m1.recovery import RecoveredMemberPairs
from .fixed_k_matching import solve_fixed_k,objective_numerator


def collect_records(optical,sar,a,chosen,matrices):
    b=a.batch_index;fo=optical.representation.original_feature_reference.descriptors[b];fs=sar.representation.original_feature_reference.descriptors[b]
    source_ids=a.source_ids[chosen];target_ids=a.target_ids[chosen]
    om=optical.members[b,source_ids];sm=sar.members[b,target_ids];ov=optical.member_valid[b,source_ids];sv=sar.member_valid[b,target_ids]
    source_norm=fo.float().norm(dim=-1).cpu().tolist();target_norm=fs.float().norm(dim=-1).cpu().tolist()
    domains=[]
    a_source=a.source_ids.cpu().tolist();a_target=a.target_ids.cpu().tolist();a_association=a.association_ids.cpu().tolist();a_score=a.scores.float().cpu().tolist()
    for i,aid in enumerate(chosen.cpu().tolist()):
        domains.append(dict(source=a_source[aid],target=a_target[aid],association=a_association[aid],probability=a_score[aid]))
    result=[];matrix_index=0;invalid_norm_edges=0;all_elements=0
    for no in range(1,om.shape[1]+1):
        for ns in range(1,sm.shape[1]+1):
            ids=torch.where((ov.sum(-1)==no)&(sv.sum(-1)==ns))[0]
            if not len(ids):continue
            matrix=matrices[matrix_index];matrix_index+=1
            assert tuple(matrix.shape)==(len(ids),no,ns)
            values=matrix.float().cpu().tolist();all_elements+=matrix.numel()
            source=om[ids][ov[ids]].reshape(-1,no).cpu().tolist();target=sm[ids][sv[ids]].reshape(-1,ns).cpu().tolist()
            for g,di in enumerate(ids.cpu().tolist()):
                d=domains[di]
                for i,u in enumerate(source[g]):
                    for j,v in enumerate(target[g]):
                        score=values[g][i][j]
                        if not math.isfinite(score):raise ValueError('Nonfinite original S2 score; cannot claim strict comparison')
                        if source_norm[u]<=1e-8 or target_norm[v]<=1e-8:invalid_norm_edges+=1;continue
                        result.append(dict(source=u,target=v,score=score,domain=di,representative_source=d['source'],representative_target=d['target'],association=d['association'],representative_probability=d['probability']))
    assert matrix_index==len(matrices)
    return result,dict(all_comparison_elements=all_elements,invalid_norm_edges=invalid_norm_edges,negative_edges=sum(r['score']<0 for r in result)),domains


def audit_baseline(edges,recovered):
    emap={(e['source'],e['target']):e for e in edges};K=len(recovered.source_ids)
    if len(emap)!=len(edges):raise ValueError('Duplicate E_n edge')
    src=recovered.source_ids.cpu().tolist();tar=recovered.target_ids.cpu().tolist();score=recovered.member_scores.float().cpu().tolist()
    if len(set(src))!=K or len(set(tar))!=K:raise ValueError('B_n is not one-to-one')
    rows=[]
    for u,v,s in zip(src,tar,score):
        if (u,v) not in emap or emap[(u,v)]['score']!=s:raise ValueError(f'B edge absent or score differs: {(u,v,s)}')
        rows.append(emap[(u,v)])
    return rows


def recovered_from_records(rows,original):
    device=original.source_ids.device
    def ids(key):return torch.tensor([r[key] for r in rows],dtype=torch.long,device=device)
    scores=torch.tensor([r['score'] for r in rows],dtype=original.member_scores.dtype,device=device)
    probabilities=torch.tensor([r['representative_probability'] for r in rows],dtype=original.representative_scores.dtype,device=device)
    diagnostics=dict(original.diagnostics)
    diagnostics.update(enter_refinement=len(rows),member_candidates_after_local_mutual=0,negative_or_zero_norm_rejected=0,
                       duplicate_pairs_removed=0,source_or_target_conflicts_removed=0,p_max_truncated=0,f_max_truncated=0,
                       selection_mode='fixed_k_exact',normal_B_for_K_diagnostics=dict(original.diagnostics))
    return RecoveredMemberPairs(ids('source'),ids('target'),ids('representative_source'),ids('representative_target'),probabilities,scores,ids('association'),diagnostics)


@contextmanager
def fixed_k_context(mode='fixed_k',profile=False):
    if mode not in ['normal_B_capture','fixed_k']:raise ValueError('Explicit fixed-K experimental mode required')
    captured={};original=pipeline.recover_members
    def sync(device):
        if profile and device.type=='cuda':torch.cuda.synchronize(device)
    def wrap(*args,**kwargs):
        optical,sar,a,cfg=args[:4];chosen=(args[5] if len(args)>5 else kwargs['selected'])[0]
        device=a.source_ids.device;matrices=[];bmm=torch.bmm
        def retain(q,k):
            matrix=bmm(q,k);matrices.append(matrix);return matrix
        sync(device);start=time.perf_counter()
        with patch('torch.bmm',retain):normal=original(*args,**kwargs)
        sync(device);normal_ms=(time.perf_counter()-start)*1000
        start=time.perf_counter();edges,edge_audit,domains=collect_records(optical,sar,a,chosen,matrices);baseline=audit_baseline(edges,normal)
        sync(device);transfer_ms=(time.perf_counter()-start)*1000
        captured.update(edges=edges,baseline_records=baseline,K=len(baseline),edge_audit=edge_audit,domains=domains,packs=(optical,sar),
                        normal_recovery_for_K_ms=normal_ms,edge_collection_D2H_and_index_audit_ms=transfer_ms,normal_recovered=normal)
        if mode=='normal_B_capture':return normal
        result=solve_fixed_k(edges,len(baseline));lower=objective_numerator(baseline,result.denominator_exponent)
        if result.objective_numerator<lower:raise AssertionError('Exact optimum below feasible B objective')
        start=time.perf_counter();new=recovered_from_records(result.selected_records,normal);sync(device);h2d_ms=(time.perf_counter()-start)*1000
        captured.update(solution=result,baseline_objective_numerator=lower,selected_H2D_ms=h2d_ms)
        return new
    with patch.object(pipeline,'recover_members',wrap):yield captured

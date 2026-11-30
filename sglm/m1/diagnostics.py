"""Semantic diagnostics and OPTIONAL offline member-support recall; no inference GT."""
import math
import torch


def semantic_statistics(output):
    output.validate();active=output.available_mask&output.valid_mask
    p=output.probabilities[active];e=output.embeddings[active];k=output.semantic_space_metadata.k
    if not len(p):return dict(available=0,valid=int(output.valid_mask.sum()),skipped='no_available_semantics')
    tiny=torch.finfo(p.dtype).tiny;mean=p.mean(0)
    entropy=-(mean*mean.clamp_min(tiny).log()).sum()
    per=-(p*p.clamp_min(tiny).log()).sum(-1)
    occupancy=torch.bincount(p.argmax(-1),minlength=k)
    return dict(available=len(p),valid=int(output.valid_mask.sum()),hard_topic_occupancy=occupancy.cpu().tolist(),
        mean_distribution=mean.detach().cpu().tolist(),mean_distribution_entropy=float(entropy.detach()),
        mean_position_entropy=float(per.detach().mean()),effective_topic_count=float(entropy.detach().exp()),
        used_hard_topics=int((occupancy>0).sum()),embedding_variance=float(e.detach().var(0,unbiased=False).mean()),
        mean_max_probability_proxy=float(p.detach().max(-1).values.mean()),quality_source=output.semantic_space_metadata.quality_source,
        calibrated=output.semantic_space_metadata.quality_calibrated,
        caveat='occupancy/entropy/variance are diagnostics, not semantic correctness, alignment or land-class accuracy')


def spatial_shuffle_within_cells(output,cell_hw,seed):
    """Diagnostic only: shuffle spatial semantics in each cell, not prototype names."""
    from dataclasses import replace
    output.validate();h,w=output.grid_metadata.feature_hw;ch,cw=cell_hw
    if min(ch,cw)<1:raise ValueError('Cell dimensions must be positive')
    generator=torch.Generator(device='cpu').manual_seed(seed)
    p=output.probabilities.clone();e=output.embeddings.clone()
    clean=None if output.consistency_probabilities is None else output.consistency_probabilities.clone()
    uncertainty=None if output.uncertainty is None else output.uncertainty.clone()
    quality=None if output.quality is None else output.quality.clone()
    for b in range(len(p)):
        for y in range(0,h,ch):
            for x in range(0,w,cw):
                ids=[yy*w+xx for yy in range(y,min(y+ch,h)) for xx in range(x,min(x+cw,w))
                    if bool(output.available_mask[b,yy*w+xx]&output.valid_mask[b,yy*w+xx])]
                indices=torch.tensor(ids,dtype=torch.long,device=p.device)
                perm=indices[torch.randperm(len(ids),generator=generator).to(p.device)]
                p[b,indices]=output.probabilities[b,perm];e[b,indices]=output.embeddings[b,perm]
                if clean is not None:clean[b,indices]=output.consistency_probabilities[b,perm]
                if uncertainty is not None:uncertainty[b,indices]=output.uncertainty[b,perm]
                if quality is not None:quality[b,indices]=output.quality[b,perm]
    return replace(output,probabilities=p,embeddings=e,uncertainty=uncertainty,quality=quality,consistency_probabilities=clean).validate()


def offline_support_recall(optical_rep,sar_rep,associations,member_pairs,pair_mask):
    """Uniform external member-pair denominator; NEVER called in provider/compressor.

    member_pairs BxLx2 supplies fixed optical/SAR original IDs. pair_mask is an
    explicit offline validity decision, shared across all compared methods.
    No coordinates or GT are used to generate candidates here.
    """
    if member_pairs.ndim!=3 or member_pairs.shape[-1]!=2 or member_pairs.dtype!=torch.long:
        raise ValueError('Offline pairs must be int64 BxLx2')
    if pair_mask.shape!=member_pairs.shape[:2] or pair_mask.dtype!=torch.bool:raise ValueError('Explicit fixed offline denominator mask required')
    if len(associations)!=len(member_pairs):raise ValueError('Offline association batch mismatch')
    records=[]
    for b,a in enumerate(associations):
        owners=[]
        for rep in [optical_rep,sar_rep]:
            rep.validate(strict=True)
            mapping=torch.full((rep.support.original_count,),-1,dtype=torch.long)
            for group in range(rep.budget):
                if not bool(rep.representative_valid_mask[b,group]):continue
                start,end=rep.support_offsets[b,group:group+2].cpu().tolist()
                ids=rep.support_indices[b,start:end].cpu()
                if len(ids.unique())!=len(ids) or bool((mapping[ids]>=0).any()):raise ValueError('Offline recall requires unique member ownership')
                mapping[ids]=group
            owners.append(mapping)
        selected={(int(i),int(j)) for i,j,v in zip(a.source_ids.cpu(),a.target_ids.cpu(),a.valid_mask.cpu()) if bool(v)}
        if a.batch_index!=b or any(not (0<=i<optical_rep.budget and 0<=j<sar_rep.budget) for i,j in selected):
            raise ValueError('Offline selected association batch/representative IDs invalid')
        truth=member_pairs[b][pair_mask[b]].cpu();hits=0
        if len(truth) and (bool((truth<0).any()) or bool((truth[:,0]>=len(owners[0])).any()) or bool((truth[:,1]>=len(owners[1])).any())):
            raise ValueError('Offline denominator member ID out of range')
        for u,v in truth.tolist():hits+=(int(owners[0][u]),int(owners[1][v])) in selected
        sizes_o=(optical_rep.support_offsets[b,1:]-optical_rep.support_offsets[b,:-1]).cpu()
        sizes_s=(sar_rep.support_offsets[b,1:]-sar_rep.support_offsets[b,:-1]).cpu()
        potential=sum(int(sizes_o[i])*int(sizes_s[j]) for i,j in selected)
        coverage=[]
        for side,(rep,owner) in enumerate(zip([optical_rep,sar_rep],owners)):
            selected_groups={edge[side] for edge in selected}
            chosen=torch.tensor([int(value) in selected_groups for value in owner],dtype=torch.bool)
            ids=torch.where(chosen)[0];h,w=rep.original_feature_reference.coarse_coordinates.feature_hw
            occupied={(min(3,(int(i)//w)*4//h),min(3,(int(i)%w)*4//w)) for i in ids}
            coverage.append(dict(selected_member_fraction=float(chosen.float().mean()),selected_grid4x4_occupied=len(occupied),
                partition_valid_member_fraction=float((owner>=0).float().mean())))
        records.append(dict(denominator=len(truth),hits=hits,recall=hits/len(truth) if len(truth) else None,
            candidate_edges=len(selected),potential_member_comparisons=potential,
            source_coverage=coverage[0],target_coverage=coverage[1],
            interpretation='potential comparisons, NOT executed fine-localization FLOPs; compare recall only with comparable candidate/member budgets'))
    return records

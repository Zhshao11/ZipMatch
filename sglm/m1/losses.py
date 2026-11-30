"""Composable semantic-only training losses. Never used by matching inference."""
from dataclasses import dataclass
import math
import torch
import torch.nn.functional as F
from .semantic import SemanticOutput,js_divergence
from .training_contract import PairSupport


@dataclass
class LossResult:
    value: torch.Tensor
    count: int
    statistics: dict


def _zero(*outputs):return sum(o.probabilities.sum()*0+o.embeddings.sum()*0 for o in outputs)


def _mask(mask,shape,device,name):
    if mask.shape!=shape or mask.dtype!=torch.bool or mask.device!=device:raise ValueError(f'{name} must be explicit boolean {shape} on output device')


def masked_class_ce(output:SemanticOutput,raw_labels,supervision_mask):
    output.validate();space=output.semantic_space_metadata
    if space.mode!='explicit_classes':raise ValueError('Class supervision requires explicit_classes, class table and mapping')
    shape=output.valid_mask.shape;device=output.probabilities.device
    if raw_labels.shape!=shape or raw_labels.dtype!=torch.long or raw_labels.device!=device:raise ValueError('Raw class labels must be int64 BxN on output device')
    _mask(supervision_mask,shape,device,'class_supervision_mask')
    eligible=supervision_mask&output.valid_mask&output.available_mask&(raw_labels!=space.ignore_index)
    mapped=torch.full_like(raw_labels,-1)
    for raw,target in space.label_map:mapped=torch.where(raw_labels==raw,target,mapped)
    if bool((eligible&(mapped<0)).any()):raise ValueError('Supervised raw label absent from declared class mapping')
    count=int(eligible.sum())
    if not count:return LossResult(_zero(output),0,dict(skipped='empty_class_supervision',requested=int(supervision_mask.sum())))
    p=output.probabilities[eligible];target=mapped[eligible]
    value=F.nll_loss(p.clamp_min(torch.finfo(p.dtype).tiny).log(),target)
    return LossResult(value,count,dict(ignored=int((supervision_mask&~eligible).sum()),loss_kind='masked_class_cross_entropy'))


def bilateral_class_ce(optical,sar,optical_labels,sar_labels,optical_supervision_mask,sar_supervision_mask):
    if optical.semantic_space_metadata!=sar.semantic_space_metadata:raise ValueError('Bilateral class spaces must match exactly')
    o=masked_class_ce(optical,optical_labels,optical_supervision_mask)
    s=masked_class_ce(sar,sar_labels,sar_supervision_mask)
    # Equal average of modalities WITH effective supervision; empty side is not evidence.
    active=int(o.count>0)+int(s.count>0)
    value=(o.value+s.value)/active if active else _zero(optical,sar)
    return LossResult(value,o.count+s.count,dict(optical_count=o.count,sar_count=s.count,optical=o.statistics,sar=s.statistics))


def _paired(optical,sar,pairs,pair_supervision_mask):
    optical.validate();sar.validate()
    if optical.semantic_space_metadata!=sar.semantic_space_metadata:raise ValueError('Pair distributions must share semantic space identity')
    if pairs.ndim!=3 or pairs.shape[-1]!=2 or pairs.dtype!=torch.long:raise ValueError('Explicit reliable pairs must be int64 BxLx2 member IDs')
    b,l,_=pairs.shape;device=optical.probabilities.device
    if b!=len(optical.probabilities) or b!=len(sar.probabilities) or pairs.device!=device or sar.probabilities.device!=device:
        raise ValueError('Pair batch/device mismatch')
    _mask(pair_supervision_mask,(b,l),device,'pair_supervision_mask')
    for side,n in [(0,optical.probabilities.shape[1]),(1,sar.probabilities.shape[1])]:
        if bool((pair_supervision_mask&((pairs[...,side]<0)|(pairs[...,side]>=n))).any()):raise ValueError('Reliable pair ID out of bounds')
    oi=pairs[...,0].clamp(0,optical.probabilities.shape[1]-1);si=pairs[...,1].clamp(0,sar.probabilities.shape[1]-1)
    bi=torch.arange(b,device=device)[:,None]
    active=pair_supervision_mask&optical.valid_mask[bi,oi]&optical.available_mask[bi,oi]&sar.valid_mask[bi,si]&sar.available_mask[bi,si]
    return bi,oi,si,active


def paired_js(optical,sar,pairs,pair_supervision_mask,*,support:PairSupport|None=None):
    bi,oi,si,active=_paired(optical,sar,pairs,pair_supervision_mask)
    if bool(pair_supervision_mask.any()):
        if support is None:raise ValueError('Enabled paired JS requires declared channel alignment and reliable pair-support provenance')
        support.validate(optical,sar,pairs,pair_supervision_mask)
    n=int(active.sum())
    if not n:return LossResult(_zero(optical,sar),0,dict(skipped='no_reliable_available_pairs',requested=int(pair_supervision_mask.sum()),
        status='disabled_not_validated',distribution='pre_prototype_dropout'))
    # Independently sampled prototype dropout must not become a consistency target.
    op=optical.consistency_probabilities if optical.consistency_probabilities is not None else optical.probabilities
    sp=sar.consistency_probabilities if sar.consistency_probabilities is not None else sar.probabilities
    value=js_divergence(op[bi,oi],sp[bi,si])[active].mean()
    return LossResult(value,n,dict(distance='symmetric_JS_natural_log',requested=int(pair_supervision_mask.sum()),
        distribution='pre_prototype_dropout',
        support=support.record(),
        caveat='consistency allows constant solutions; reliability supplied externally, not inferred from geometry'))


def configured_paired_js(optical,sar,*,enabled=False,pairs=None,pair_supervision_mask=None,support=None):
    """Default OFF. Do not invent same-coordinate IDs or all-one reliability masks."""
    if type(enabled)!=bool:raise ValueError('JS enable flag must be explicit boolean')
    if not enabled:
        if pairs is not None or pair_supervision_mask is not None or support is not None:
            raise ValueError('Disabled JS accepts no latent pair data; explicitly enable with verified support')
        optical.validate();sar.validate()
        return LossResult(_zero(optical,sar),0,dict(status='disabled_not_validated',distribution='pre_prototype_dropout'))
    if pairs is None or pair_supervision_mask is None or support is None:
        raise ValueError('Enabled JS needs explicit member pairs, reliable mask and evidence')
    return paired_js(optical,sar,pairs,pair_supervision_mask,support=support)


def embedding_contrast(optical,sar,pairs,pair_supervision_mask,negative_sar_ids,negative_mask,temperature=.1):
    """Optical anchors, explicit SAR positives AND negatives. No implicit negatives.

    Negative IDs BxLxT. An anchor without a legal negative is skipped, not changed
    to another objective. Declared negatives can still be physical false negatives.
    """
    if not math.isfinite(temperature) or temperature<=0:raise ValueError('Contrast temperature must be positive')
    bi,oi,si,active=_paired(optical,sar,pairs,pair_supervision_mask)
    if negative_sar_ids.ndim!=3 or negative_sar_ids.shape[:2]!=active.shape or negative_sar_ids.dtype!=torch.long or negative_sar_ids.device!=pairs.device:
        raise ValueError('Explicit negative IDs must be int64 BxLxT')
    _mask(negative_mask,negative_sar_ids.shape,pairs.device,'negative_mask')
    ns=sar.embeddings.shape[1]
    if bool((negative_mask&((negative_sar_ids<0)|(negative_sar_ids>=ns))).any()):raise ValueError('Negative ID out of range')
    if bool((negative_mask&(negative_sar_ids==si[:,:,None])).any()):raise ValueError('Positive target cannot also be explicit negative')
    safe=negative_sar_ids.clamp(0,ns-1);bn=bi[:,:,None]
    legal=negative_mask&sar.valid_mask[bn,safe]&sar.available_mask[bn,safe]
    if negative_sar_ids.shape[-1]==0:return LossResult(_zero(optical,sar),0,dict(skipped='no_explicit_negatives'))
    active &= legal.any(-1);n=int(active.sum())
    if not n:return LossResult(_zero(optical,sar),0,dict(skipped='no_anchors_with_legal_negatives'))
    q=F.normalize(optical.embeddings[bi,oi][active],dim=-1)
    pos=F.normalize(sar.embeddings[bi,si][active],dim=-1)
    neg=F.normalize(sar.embeddings[bn,safe][active],dim=-1)
    logits=torch.cat([(q*pos).sum(-1,keepdim=True),(q[:,None]*neg).sum(-1).masked_fill(~legal[active],-torch.inf)],-1)/temperature
    return LossResult(F.cross_entropy(logits,torch.zeros(n,dtype=torch.long,device=pairs.device)),n,
        dict(negative_count=int(legal[active].sum()),risk='externally declared negatives may be false negatives; no hidden in-batch negatives'))


def batch_occupancy_regularizer(output):
    output.validate();active=output.valid_mask&output.available_mask;n=int(active.sum())
    if not n:return LossResult(_zero(output),0,dict(skipped='no_available_semantics'))
    mean=output.probabilities[active].mean(0)
    value=(mean*mean.clamp_min(torch.finfo(mean.dtype).tiny).log()).sum()+math.log(len(mean))
    return LossResult(value.clamp_min(0),n,dict(scope='batch_all_available_locations',not_semantic_quality=True))


def embedding_variance_regularizer(output,minimum_std=.1):
    output.validate()
    if not math.isfinite(minimum_std) or minimum_std<=0:raise ValueError('Variance floor must be positive')
    values=output.embeddings[output.valid_mask&output.available_mask];n=len(values)
    if n<2:return LossResult(_zero(output),0,dict(skipped='fewer_than_two_embeddings',available=n))
    std=(values.var(0,unbiased=False)+1e-8).sqrt()
    return LossResult(F.relu(minimum_std-std).mean(),n,dict(mean_embedding_std=float(std.detach().mean()),scope='batch_not_per_image'))

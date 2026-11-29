"""Representation-driven matching; frozen v1 remains in sglm.identity.

Fixed budgets per side, batch-local CSR with optional trailing member padding.
Only an identity builder/localizer is implemented. Arbitrary representations
can be associated, but do not silently acquire a multi-member localizer/loss.
"""
from dataclasses import dataclass, field
import torch
from .identity import (Coordinates, OriginalFeatureReference,
    RepresentativeAssociations, LocalizedMatches)
from .t05 import UniformB0


def _version(tensor):
    try:
        return tensor._version
    except RuntimeError as error:
        raise ValueError('Static CSR must be built outside inference_mode so mutation can be detected') from error


@dataclass(frozen=True)
class SupportLayout:
    indices: torch.Tensor  # BxM, local original-member IDs; unused tail is -1
    offsets: torch.Tensor  # Bx(R+1), last offset is each item's active length <= M
    original_count: int
    _certificate: tuple = field(default=(), repr=False)
    _identity: bool = field(default=False, repr=False)

    @classmethod
    def checked(cls, indices, offsets, original_count):
        layout=cls(indices,offsets,original_count)
        layout.validate()
        b,r1=offsets.shape;r=r1-1
        expected=torch.arange(r,device=indices.device).expand(b,-1)
        expected_off=torch.arange(r+1,device=indices.device).expand(b,-1)
        identity=(r==original_count and indices.shape==(b,r) and
            torch.equal(indices,expected) and torch.equal(offsets,expected_off))
        return cls(indices,offsets,original_count,
            (id(indices),_version(indices),id(offsets),_version(offsets)),identity)

    def assert_unchanged(self):
        # Python metadata/version checks only: no GPU tensor reductions or waits.
        actual=(id(self.indices),_version(self.indices),id(self.offsets),_version(self.offsets))
        if actual != self._certificate:
            raise ValueError('CSR is uncertified or mutated; rebuild with SupportLayout.checked')

    def validate(self):
        idx,off=self.indices,self.offsets
        if self.original_count<=0 or idx.ndim!=2 or off.ndim!=2 or off.shape[0]!=idx.shape[0] or off.shape[1]<2:
            raise ValueError('CSR batch/shape/original count mismatch')
        if idx.dtype!=torch.long or off.dtype!=torch.long or idx.device!=off.device:
            raise ValueError('CSR requires int64 tensors on one device')
        capacity=idx.shape[1]
        if bool(((off[:,0]!=0)|(off[:,-1]<0)|(off[:,-1]>capacity)).any()) or bool((off[:,1:]<off[:,:-1]).any()):
            raise ValueError('Invalid CSR offsets')
        active=torch.arange(capacity,device=idx.device)[None]<off[:,-1:]
        if bool((active&((idx<0)|(idx>=self.original_count))).any()) or bool((~active&(idx!=-1)).any()):
            raise ValueError('Illegal batch-local member index or non--1 padding')


@dataclass(frozen=True)
class Representation:
    representative_features: torch.Tensor  # BxR_fixedxD, fixed budget PER SIDE
    representative_anchors: torch.Tensor  # BxR_fixedx2, image pixels, arbitrary anchors
    representative_valid_mask: torch.Tensor  # BxR_fixed, invalid slots keep their IDs
    support: SupportLayout
    original_feature_reference: OriginalFeatureReference

    @property
    def support_indices(self):return self.support.indices

    @property
    def support_offsets(self):return self.support.offsets

    @property
    def budget(self):return self.representative_features.shape[1]

    def validate(self,strict=False):
        f=self.representative_features
        if f.ndim!=3 or f.shape[1]<1 or not f.is_floating_point():
            raise ValueError('Expected floating BxR_fixedxD, R>=1')
        b,r,_=f.shape;ref=self.original_feature_reference
        if self.representative_anchors.shape!=(b,r,2) or not self.representative_anchors.is_floating_point():
            raise ValueError('Anchor shape/dtype mismatch')
        if self.representative_valid_mask.shape!=(b,r) or self.representative_valid_mask.dtype!=torch.bool:
            raise ValueError('Mask shape/dtype mismatch')
        if self.support.offsets.shape!=(b,r+1) or self.support.indices.shape[0]!=b:
            raise ValueError('Fixed budget/CSR mismatch')
        if ref.descriptors.shape[0]!=b or ref.descriptors.shape[1]!=self.support.original_count or ref.fine_features.shape[0]!=b:
            raise ValueError('Original feature batch/count mismatch')
        tensors=[self.representative_anchors,self.representative_valid_mask,self.support.indices,self.support.offsets,
            ref.descriptors,ref.fine_features,ref.coarse_coordinates.valid_pixel_mask,ref.fine_coordinates.valid_pixel_mask]
        if any(t.device!=f.device for t in tensors):raise ValueError('Mixed representation devices')
        if any(c.valid_pixel_mask.shape[0]!=b for c in [ref.coarse_coordinates,ref.fine_coordinates]):
            raise ValueError('Coordinate mask batch mismatch')
        self.support.assert_unchanged()
        nonempty=(~self.representative_valid_mask | (self.support.offsets[:,1:]>self.support.offsets[:,:-1])).all()
        if strict:
            self.support.validate()
            if not bool(nonempty):
                raise ValueError('Valid representative has empty support')
            if not bool(torch.isfinite(f).all()) or not bool(torch.isfinite(self.representative_anchors).all()):
                raise ValueError('Nonfinite representative descriptor/anchor')
        else:
            torch._assert_async(nonempty,'Valid representative has empty support')

    def require_identity(self):
        self.support.assert_unchanged()
        if not self.support._identity:
            raise NotImplementedError('Identity localizer/loss rejects non-identity or multi-member support')


class IdentityBuilder:
    """Cache static certified topology once; descriptors/fine caches remain aliases."""
    def __init__(self):self._cache={}

    def __call__(self,reference,valid_mask):
        f=reference.descriptors;b,n,_=f.shape;c=reference.coarse_coordinates;h,w=c.feature_hw
        if n!=h*w or valid_mask.shape!=(b,h,w):raise ValueError('Identity grid/mask mismatch')
        key=(b,n,str(f.device),c.image_hw,c.feature_hw)
        if key not in self._cache:
            # Even when predict runs in inference_mode, static tensors retain
            # version counters. No learned features are copied or detached.
            with torch.inference_mode(False):
                ids=torch.arange(n,device=f.device)
                indices=ids[None].expand(b,-1)
                offsets=torch.arange(n+1,device=f.device)[None].expand(b,-1)
                support=SupportLayout.checked(indices,offsets,n)
                xy=torch.stack([ids%w,ids//w],-1).float()
                anchors=c.feature_to_image(xy)[None].expand(b,-1,-1)
            self._cache[key]=(support,anchors)
        support,anchors=self._cache[key]
        return Representation(f,anchors,valid_mask.flatten(1),support,reference)


def correlate_representations(optical,sar,log_temperature,no_match,check_mode='normal'):
    if check_mode not in ('normal','strict'):raise ValueError('Unknown check mode')
    for rep in (optical,sar):rep.validate(strict=check_mode=='strict')
    do,ds=optical.representative_features,sar.representative_features
    if do.shape[0]!=ds.shape[0] or do.shape[2]!=ds.shape[2] or do.dtype!=ds.dtype or do.device!=ds.device:
        raise ValueError('Association batch/channel/dtype/device mismatch')
    b,ro,_=do.shape;rs=ds.shape[1]
    correlation=torch.bmm(do,ds.transpose(1,2))
    logits=correlation.float()/log_temperature.exp().clamp(.02,.5)
    logits=logits.masked_fill(~sar.representative_valid_mask[:,None],-torch.inf)
    row=torch.cat([logits,no_match.float().expand(b,ro,1)],-1)
    # Keep independent temperature expressions as in frozen B0. Sharing this
    # subexpression changes FP32 backward accumulation and breaks exact gradients.
    reverse=correlation.transpose(1,2).float()/log_temperature.exp().clamp(.02,.5)
    reverse=reverse.masked_fill(~optical.representative_valid_mask[:,None],-torch.inf)
    reverse=torch.cat([reverse,no_match.float().expand(b,rs,1)],-1)
    return dict(representations=(optical,sar),coarse_correlation=correlation,row_logits=row,reverse_logits=reverse)


def associate_representatives(output,index,min_probability,mutual=True):
    optical,sar=output['representations'];ro,rs=optical.budget,sar.budget
    if not 0<=index<len(optical.representative_features):raise ValueError('Batch index out of range')
    # IDs come directly from row/column indices, never from anchor coordinates.
    confidence,target=output['row_logits'][index].float().softmax(-1).max(-1)
    source=torch.arange(ro,device=target.device)
    valid=optical.representative_valid_mask[index]&(target<rs)&(confidence>=min_probability)
    if mutual:
        reverse=output['reverse_logits'][index].argmax(-1)
        valid &= reverse[target.clamp_max(rs-1)]==source
    source,target,confidence=source[valid],target[valid],confidence[valid]
    return RepresentativeAssociations(index,source,target,confidence,
        torch.ones_like(source,dtype=torch.bool),torch.arange(len(source),device=source.device))


class IdentityLocalizer:
    def __call__(self,head,a,optical,sar,check_mode='normal'):
        # Full representation validation already ran ONCE in correlate, not B times.
        for rep in (optical,sar):rep.require_identity()
        i=a.batch_index;n=len(a.source_ids)
        if not 0<=i<len(optical.representative_features):raise ValueError('Association batch out of range')
        if any(t.shape!=(n,) for t in [a.target_ids,a.scores,a.valid_mask,a.association_ids]):
            raise ValueError('Association shapes disagree')
        if a.valid_mask.dtype!=torch.bool or any(t.dtype!=torch.long for t in [a.source_ids,a.target_ids,a.association_ids]):
            raise ValueError('Association mask/ID types disagree')
        if any(t.device!=optical.representative_features.device for t in [a.source_ids,a.target_ids,a.scores,a.valid_mask,a.association_ids]):
            raise ValueError('Association device mismatch')
        # These are matched IDs, not checks of the whole batch CSR. In normal
        # mode torch._assert_async checks bounds on device, without host reads.
        for ids,rep in [(a.source_ids,optical),(a.target_ids,sar)]:
            condition=((ids>=0)&(ids<rep.budget)).all()
            if check_mode=='strict':
                if not bool(condition):raise ValueError('Representative ID out of range')
            else:torch._assert_async(condition,'Representative ID out of range')
        source=optical.representative_anchors[i,a.source_ids]
        target=sar.representative_anchors[i,a.target_ids]
        fo,fs=optical.original_feature_reference,sar.original_feature_reference
        result=head(fo.fine_features[i:i+1],fs.fine_features[i:i+1],source,target,
            fo.fine_coordinates.valid_pixel_mask[i:i+1],fs.fine_coordinates.valid_pixel_mask[i:i+1])
        valid=a.valid_mask&optical.representative_valid_mask[i,a.source_ids]&sar.representative_valid_mask[i,a.target_ids]
        valid &= result.get('valid',torch.ones(n,device=source.device,dtype=torch.bool))
        return LocalizedMatches(source,result['target'],a.scores,valid,a.association_ids,a)


class RepresentationMatcher(UniformB0):
    def __init__(self,config,check_mode='normal',representation_builder=None,representative_budgets=(1024,1024),sar_representation_builder=None):
        if check_mode not in ('normal','strict'):raise ValueError('Unknown check mode')
        if len(representative_budgets)!=2 or min(representative_budgets)<1:raise ValueError('Two positive fixed budgets required')
        super().__init__(config,k=1024)
        self.check_mode=check_mode;self.representative_budgets=tuple(representative_budgets)
        self.representation_builder=IdentityBuilder() if representation_builder is None else representation_builder
        self.sar_representation_builder=sar_representation_builder
        self.localization_adapter=IdentityLocalizer()

    def forward(self,optical,sar_aug,optical_valid_mask,sar_aug_valid_mask):
        features=self.encode(optical,sar_aug,optical_valid_mask,sar_aug_valid_mask)
        reps=[]
        for side,mask in [('optical',optical_valid_mask),('sar',sar_aug_valid_mask)]:
            ref=OriginalFeatureReference(features[side+'_descriptors'],features[side+'_fine'],
                Coordinates.native((256,256),(32,32),mask),
                Coordinates.native((256,256),tuple(features[side+'_fine'].shape[-2:]),mask))
            builder=self.sar_representation_builder if side=='sar' and self.sar_representation_builder is not None else self.representation_builder
            reps.append(builder(ref,features[side+'_coarse_mask']))
        if tuple(rep.budget for rep in reps)!=self.representative_budgets:
            raise ValueError('Builder changed declared per-side fixed representative budgets')
        output=correlate_representations(*reps,self.log_temperature,self.no_match,self.check_mode)
        return dict(**features,**output)

    def associate(self,output,index):
        return associate_representatives(output,index,self.min_probability,self.mutual)

    def coarse_matches(self,output,index):
        a=self.associate(output,index);optical,sar=output['representations']
        return optical.representative_anchors[index,a.source_ids],sar.representative_anchors[index,a.target_ids],a.scores

    def localize(self,output,associations):
        return self.localization_adapter(self.local,associations,*output['representations'],self.check_mode)

    @torch.no_grad()
    def predict(self,optical,sar_aug,optical_valid_mask,sar_aug_valid_mask):
        output=self(optical,sar_aug,optical_valid_mask,sar_aug_valid_mask);results=[]
        for i in range(len(optical)):
            a=self.associate(output,i);p=self.localize(output,a);v=p.valid_mask
            target_rep=output['representations'][1]
            results.append(dict(source=p.source_points[v],target=p.target_points[v],score=p.scores[v],
                coarse_target=target_rep.representative_anchors[i,a.target_ids[v]],attempted_refinements=len(a.source_ids),
                source_representative_ids=a.source_ids[v],target_representative_ids=a.target_ids[v],
                association_ids=p.association_ids[v],local_window_source='predicted_coarse_only',
                member_support='singleton_coarse_cell',local_search_window='original_SAR_7x7_stride2'))
        return results

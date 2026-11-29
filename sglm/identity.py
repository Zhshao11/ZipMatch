"""Identity representation contracts around the unchanged, full-budget T05 matcher.

IDs are row-major and LOCAL to a batch item. Invalid cells occupy masked slots.
The CSR rows include these slots; a valid representative has exactly one member.
No descriptor/fine feature cache is copied. No GT is accepted by this module.
"""
from dataclasses import dataclass
from typing import Protocol
import torch
from .model import coarse_xy
from .t05 import UniformB0


@dataclass(frozen=True)
class Coordinates:
    original_hw: tuple
    image_hw: tuple
    feature_hw: tuple
    crop_xy: tuple
    crop_hw: tuple
    resized_hw: tuple
    padding_ltrb: tuple
    valid_pixel_mask: torch.Tensor

    def __post_init__(self):
        if min(*self.original_hw, *self.image_hw, *self.feature_hw, *self.crop_hw, *self.resized_hw) <= 0:
            raise ValueError('Sizes must be positive')
        l,t,r,b = self.padding_ltrb
        x,y = self.crop_xy
        if min(l,t,r,b,x,y) < 0 or x+self.crop_hw[1] > self.original_hw[1] or y+self.crop_hw[0] > self.original_hw[0]:
            raise ValueError('Invalid crop/padding')
        if self.image_hw != (self.resized_hw[0]+t+b,self.resized_hw[1]+l+r):
            raise ValueError('Image size disagrees with resize/padding')
        if self.valid_pixel_mask.ndim != 3 or self.valid_pixel_mask.dtype != torch.bool or self.valid_pixel_mask.shape[-2:] != self.image_hw:
            raise ValueError('Expected boolean BxHxW valid region')

    @classmethod
    def native(cls, image_hw, feature_hw, mask):
        return cls(image_hw,image_hw,feature_hw,(0,0),image_hw,image_hw,(0,0,0,0),mask)

    def feature_to_image(self, xy):
        # All sizes are (H,W); coordinates are (x,y), zero-origin pixel centers.
        xy=xy if xy.is_floating_point() else xy.float()
        scale=xy.new_tensor([self.image_hw[1]/self.feature_hw[1],self.image_hw[0]/self.feature_hw[0]])
        return (xy+.5)*scale-.5

    def image_to_feature(self, xy):
        xy=xy if xy.is_floating_point() else xy.float()
        scale=xy.new_tensor([self.image_hw[1]/self.feature_hw[1],self.image_hw[0]/self.feature_hw[0]])
        return (xy+.5)/scale-.5

    def original_to_image(self, xy):
        xy=xy if xy.is_floating_point() else xy.float()
        scale=xy.new_tensor([self.resized_hw[1]/self.crop_hw[1],self.resized_hw[0]/self.crop_hw[0]])
        return (xy-xy.new_tensor(self.crop_xy)+.5)*scale-.5+xy.new_tensor(self.padding_ltrb[:2])

    def image_to_original(self, xy):
        xy=xy if xy.is_floating_point() else xy.float()
        scale=xy.new_tensor([self.resized_hw[1]/self.crop_hw[1],self.resized_hw[0]/self.crop_hw[0]])
        return (xy-xy.new_tensor(self.padding_ltrb[:2])+.5)/scale-.5+xy.new_tensor(self.crop_xy)


@dataclass
class OriginalFeatureReference:
    descriptors: torch.Tensor  # BxNxD, original cache, no clone/detach
    fine_features: torch.Tensor  # BxCxHfxWf, original cache
    coarse_coordinates: Coordinates
    fine_coordinates: Coordinates


@dataclass
class Representation:
    representative_features: torch.Tensor  # BxNxD, same tensor as descriptors
    representative_anchors: torch.Tensor  # BxNx2, input IMAGE pixel centers
    representative_valid_mask: torch.Tensor  # BxN; invalid padded slots are not candidates
    support_indices: torch.Tensor  # BxM, batch-LOCAL original feature IDs
    support_offsets: torch.Tensor  # Bx(N+1), CSR into each batch item's own indices
    original_feature_reference: OriginalFeatureReference

    def validate(self):
        b,n,_=self.representative_features.shape
        ref=self.original_feature_reference
        if self.representative_anchors.shape != (b,n,2) or self.representative_valid_mask.shape != (b,n):
            raise ValueError('Representation shape mismatch')
        if self.representative_valid_mask.dtype != torch.bool:
            raise ValueError('Representative mask must be boolean')
        if self.support_indices.dtype != torch.long or self.support_offsets.dtype != torch.long:
            raise ValueError('CSR indices must be int64')
        if self.support_offsets.shape != (b,n+1) or self.support_indices.ndim != 2 or self.support_indices.shape[0] != b:
            raise ValueError('CSR shape mismatch')
        off,idx=self.support_offsets,self.support_indices
        if bool((off[:,0]!=0).any() or (off[:,-1]!=idx.shape[1]).any() or (off[:,1:]<off[:,:-1]).any()):
            raise ValueError('Invalid CSR offsets')
        if bool((idx<0).any() or (idx>=ref.descriptors.shape[1]).any()):
            raise ValueError('Support index outside batch-local original feature range')
        if ref.descriptors.shape[0] != b or ref.fine_features.shape[0] != b:
            raise ValueError('Original feature batch mismatch')

    def require_identity(self):
        self.validate()
        b,n,_=self.representative_features.shape
        if bool(((self.support_offsets[:,1:]-self.support_offsets[:,:-1])!=1).any()):
            raise NotImplementedError('Legacy localizer supports singleton members only; multi-member support requires a new localizer')
        expected=torch.arange(n,device=self.support_indices.device).expand(b,-1)
        if not torch.equal(self.support_indices,expected):
            raise NotImplementedError('Legacy localizer requires the identity member mapping')


class RepresentationBuilder(Protocol):
    def __call__(self, reference: OriginalFeatureReference, valid_mask: torch.Tensor) -> Representation: ...


class IdentityBuilder:
    def __call__(self, reference, valid_mask):
        features=reference.descriptors
        b,n,_=features.shape
        h,w=reference.coarse_coordinates.feature_hw
        if n != h*w or valid_mask.shape != (b,h,w):
            raise ValueError('Feature grid/mask mismatch')
        ids=torch.arange(n,device=features.device)
        xy=torch.stack([ids%w,ids//w],-1).float()
        anchors=reference.coarse_coordinates.feature_to_image(xy)
        return Representation(features,anchors[None].expand(b,-1,-1),valid_mask.flatten(1),
            ids[None].expand(b,-1),torch.arange(n+1,device=features.device)[None].expand(b,-1),reference)


@dataclass
class RepresentativeAssociations:
    batch_index: int
    source_ids: torch.Tensor
    target_ids: torch.Tensor
    scores: torch.Tensor
    valid_mask: torch.Tensor
    association_ids: torch.Tensor  # local to this batch item, stable before localization


@dataclass
class LocalizedMatches:
    source_points: torch.Tensor
    target_points: torch.Tensor
    scores: torch.Tensor
    valid_mask: torch.Tensor
    association_ids: torch.Tensor
    associations: RepresentativeAssociations


def localize_identity(local_head, associations, optical, sar):
    # Member support is one coarse cell. The original SAR search window is 7x7
    # stride-2 samples (+/-6 image pixels); these are NOT support members.
    optical.require_identity();sar.require_identity()
    a=associations;i=a.batch_index
    if not 0<=i<len(optical.representative_features) or not 0<=i<len(sar.representative_features):
        raise ValueError('Association batch index out of range')
    count=len(a.source_ids)
    if any(x.shape != (count,) for x in (a.target_ids,a.scores,a.valid_mask,a.association_ids)):
        raise ValueError('Association shape mismatch')
    if a.valid_mask.dtype != torch.bool or a.association_ids.dtype != torch.long:
        raise ValueError('Association mask must be boolean and provenance IDs int64')
    for ids,rep in ((a.source_ids,optical),(a.target_ids,sar)):
        if ids.dtype != torch.long or bool((ids<0).any() or (ids>=rep.representative_features.shape[1]).any()):
            raise ValueError('Representative ID out of range')
    source=optical.representative_anchors[i,a.source_ids]
    target=sar.representative_anchors[i,a.target_ids]
    ro,rs=optical.original_feature_reference,sar.original_feature_reference
    result=local_head(ro.fine_features[i:i+1],rs.fine_features[i:i+1],source,target,
        ro.fine_coordinates.valid_pixel_mask[i:i+1],rs.fine_coordinates.valid_pixel_mask[i:i+1])
    valid=a.valid_mask & optical.representative_valid_mask[i,a.source_ids] & sar.representative_valid_mask[i,a.target_ids]
    valid=valid & result.get('valid',torch.ones(count,dtype=torch.bool,device=source.device))
    return LocalizedMatches(source,result['target'],a.scores,valid,a.association_ids,a)


class IdentityMatcher(UniformB0):
    """Same parameter keys, same backbone/association/local math, no new network."""
    def __init__(self,config,representation_mode='identity'):
        if representation_mode != 'identity':
            raise NotImplementedError('Only identity is implemented in this foundation')
        super().__init__(config,k=1024)
        self.representation_builder=IdentityBuilder()

    def forward(self,optical,sar_aug,optical_valid_mask,sar_aug_valid_mask):
        if self.k != 1024:
            raise ValueError('Foundation uses all 1024 cells; query compression is disabled')
        features=self.encode(optical,sar_aug,optical_valid_mask,sar_aug_valid_mask)
        reps=[]
        for side,mask in (('optical',optical_valid_mask),('sar',sar_aug_valid_mask)):
            coarse=Coordinates.native((256,256),(32,32),mask)
            fine=Coordinates.native((256,256),tuple(features[side+'_fine'].shape[-2:]),mask)
            ref=OriginalFeatureReference(features[side+'_descriptors'],features[side+'_fine'],coarse,fine)
            reps.append(self.representation_builder(ref,features[side+'_coarse_mask']))
        # Identity aliases the descriptor cache used by the unchanged correlation.
        output=self.correlate(features)
        output['representations']=tuple(reps)
        return output

    def associate(self,output,index):
        source,target,scores=super().coarse_matches(output,index)
        # Exact inverse of existing coarse_xy: integer IDs -> 8*x+3.5.
        def ids(xy):
            cells=((xy-3.5)/8).long()
            return cells[:,1]*32+cells[:,0]
        count=len(scores)
        return RepresentativeAssociations(index,ids(source),ids(target),scores,
            torch.ones(count,dtype=torch.bool,device=scores.device),torch.arange(count,device=scores.device))

    def localize(self,output,associations):
        return localize_identity(self.local,associations,*output['representations'])

    @torch.no_grad()
    def predict(self,optical,sar_aug,optical_valid_mask,sar_aug_valid_mask):
        output=self(optical,sar_aug,optical_valid_mask,sar_aug_valid_mask)
        results=[]
        for i in range(len(optical)):
            a=self.associate(output,i);p=self.localize(output,a);v=p.valid_mask
            results.append(dict(source=p.source_points[v],target=p.target_points[v],score=p.scores[v],
                coarse_target=coarse_xy(a.target_ids[v],32),attempted_refinements=len(a.source_ids),
                source_representative_ids=a.source_ids[v],target_representative_ids=a.target_ids[v],
                association_ids=p.association_ids[v],local_window_source='predicted_coarse_only',
                member_support='singleton_coarse_cell',local_search_window='original_SAR_7x7_stride2'))
        return results

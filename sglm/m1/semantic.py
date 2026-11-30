"""Single-image providers, modality-private heads, ONE shared prototype bank."""
from dataclasses import dataclass, asdict
import math
from typing import Protocol
import torch
from torch import nn
import torch.nn.functional as F
from .grid import GridMetadata,GridValidity,align_features


@dataclass(frozen=True)
class ImageBinding:
    """Caller-owned per-image cache identity. IDs are ordered as the tensor batch.

    preprocessing_id must identify the complete preprocessing recipe, including
    radiometry/version; spatial transforms are additionally checked via GridMetadata.
    Optional content hashes are SHA256 of each actual preprocessed CxHxW tensor
    (dtype/shape + contiguous CPU bytes), not file hashes. Without hashes, sample
    identity relies on the caller's truthful IDs and is not content authentication.
    """
    sample_ids: tuple[str,...]
    modality: str
    preprocessing_id: str
    input_sha256: tuple[str,...] = ()

    def __post_init__(self):
        if not isinstance(self.sample_ids,tuple) or not self.sample_ids or any(not isinstance(s,str) or not s for s in self.sample_ids):
            raise ValueError('Binding requires ordered nonempty sample IDs')
        if self.modality not in ('optical','sar') or not isinstance(self.preprocessing_id,str) or not self.preprocessing_id:
            raise ValueError('Binding requires modality and explicit preprocessing identity')
        if self.input_sha256 and (not isinstance(self.input_sha256,tuple) or len(self.input_sha256)!=len(self.sample_ids) or
            any(not isinstance(h,str) or len(h)!=64 or any(c not in '0123456789abcdef' for c in h) for h in self.input_sha256)):
            raise ValueError('Binding input hashes must be one lowercase SHA256 per sample')

    def check_request(self,modality,batch_size):
        if self.modality!=modality or len(self.sample_ids)!=batch_size:
            raise ValueError('Binding modality/batch differs from requested image')


def image_content_hashes(images):
    """Optional strict content binding; explicit device->CPU transfer, not free."""
    import hashlib
    if images.ndim!=4:raise ValueError('Content binding expects BxCxHxW input images')
    result=[]
    for sample in images.detach().cpu().contiguous():
        digest=hashlib.sha256()
        digest.update(str(sample.dtype).encode());digest.update(str(tuple(sample.shape)).encode())
        digest.update(sample.reshape(-1).view(torch.uint8).numpy().tobytes())
        result.append(digest.hexdigest())
    return tuple(result)


@dataclass(frozen=True)
class SemanticSpace:
    mode: str  # explicit_classes | latent_topics | synthetic_test; never inferred
    k: int
    space_id: str
    version: str
    initialization: str  # e.g. random_untrained / external_checkpoint / synthetic_fixture
    checkpoint_id: str | None = None
    class_names: tuple[str,...] = ()
    ignore_index: int | None = None
    label_map: tuple[tuple[int,int],...] = ()  # external raw label -> prototype/class ID
    quality_source: str = 'none'
    quality_calibrated: bool = False

    def __post_init__(self):
        if self.mode not in ('explicit_classes','latent_topics','synthetic_test') or type(self.k)!=int or self.k<2:
            raise ValueError('Explicit semantic mode and K>=2 required')
        if not self.space_id or not self.version or not self.initialization:raise ValueError('Missing semantic space/version/initialization identity')
        if self.mode=='explicit_classes':
            mapping=dict(self.label_map)
            if len(self.class_names)!=self.k or len(set(self.class_names))!=self.k or any(not n for n in self.class_names):
                raise ValueError('Explicit classes require K distinct nonempty names')
            if type(self.ignore_index)!=int or len(mapping)!=len(self.label_map) or not mapping:
                raise ValueError('Explicit classes require ignore definition and unique raw label mapping')
            if self.ignore_index in mapping or set(mapping.values())!=set(range(self.k)) or any(type(x)!=int or type(y)!=int for x,y in self.label_map):
                raise ValueError('Label mapping must cover classes, exclude ignore, and use integer IDs')
        elif self.class_names or self.ignore_index is not None or self.label_map:
            raise ValueError('Latent/synthetic prototypes must not masquerade as named land classes')
        if self.quality_calibrated and self.quality_source=='none':raise ValueError('Calibration needs a named quality source')


def js_divergence(p,q):
    """Natural-log JS, including exact zero probabilities; returns [...]."""
    m=(p+q)*.5
    tiny=torch.finfo(p.dtype).tiny
    lp=p.clamp_min(tiny).log();lq=q.clamp_min(tiny).log();lm=m.clamp_min(tiny).log()
    return (.5*((p*(lp-lm)).sum(-1)+(q*(lq-lm)).sum(-1))).clamp_min(0)


@dataclass(frozen=True)
class EdgeBoundary:
    horizontal: torch.Tensor  # BxHg x(Wg-1), JS/log2
    vertical: torch.Tensor  # Bx(Hg-1)xWg
    horizontal_available: torch.Tensor
    vertical_available: torch.Tensor


@dataclass(frozen=True)
class SemanticOutput:
    probabilities: torch.Tensor  # BxNgrid xK; unavailable/invalid entries are ZERO
    embeddings: torch.Tensor  # BxNgrid xDs
    available_mask: torch.Tensor  # BxNgrid, legal usable semantics, not pair supervision
    valid_mask: torch.Tensor  # BxNgrid, image validity, not matching/common visibility
    grid_metadata: GridMetadata
    semantic_space_metadata: SemanticSpace
    uncertainty: torch.Tensor | None = None  # entropy/log K, not calibrated error probability
    quality: torch.Tensor | None = None  # optional external/declared proxy in [0,1]
    consistency_probabilities: torch.Tensor | None = None  # pre-dropout distribution, differentiable
    prototype_dropout_applied: bool = False
    image_binding: ImageBinding | None = None

    def validate(self,probability_atol=1e-5):
        p,e=self.probabilities,self.embeddings;space=self.semantic_space_metadata
        if p.ndim!=3 or p.shape[1:]!=(self.grid_metadata.n,space.k) or not p.is_floating_point():
            raise ValueError('Semantic probability shape/K/grid mismatch')
        b,n,_=p.shape
        if e.ndim!=3 or e.shape[:2]!=(b,n) or e.shape[-1]<1 or not e.is_floating_point():raise ValueError('Semantic embeddings must be BxNxDs')
        for mask in [self.available_mask,self.valid_mask]:
            if mask.shape!=(b,n) or mask.dtype!=torch.bool or mask.device!=p.device:raise ValueError('Semantic masks must be boolean BxN on probability device')
        if e.device!=p.device or not bool(torch.isfinite(p).all()) or not bool(torch.isfinite(e).all()):
            raise ValueError('Nonfinite/mixed-device semantic probabilities or embeddings')
        if bool((p<0).any()) or bool((self.available_mask&~self.valid_mask).any()):raise ValueError('Negative probability or available semantics outside valid image')
        active=self.available_mask&self.valid_mask
        if not torch.allclose(p.sum(-1)[active],torch.ones_like(p.sum(-1)[active]),atol=probability_atol,rtol=0):
            raise ValueError('Usable semantic probabilities must sum to one')
        if bool((p[~active]!=0).any()):raise ValueError('Unavailable/invalid probabilities must be zero, not a trusted class')
        if self.prototype_dropout_applied and self.consistency_probabilities is None:
            raise ValueError('Prototype dropout requires an undropped consistency distribution')
        clean=self.consistency_probabilities
        if clean is not None:
            if clean.shape!=p.shape or clean.device!=p.device or not clean.is_floating_point() or not bool(torch.isfinite(clean).all()) or bool((clean<0).any()):
                raise ValueError('Invalid pre-dropout consistency probabilities')
            if not torch.allclose(clean.sum(-1)[active],torch.ones_like(clean.sum(-1)[active]),atol=probability_atol,rtol=0) or bool((clean[~active]!=0).any()):
                raise ValueError('Pre-dropout probabilities must normalize on available positions and be zero elsewhere')
        if self.image_binding is not None and len(self.image_binding.sample_ids)!=b:
            raise ValueError('Semantic image binding batch mismatch')
        for name,value in [('uncertainty',self.uncertainty),('quality',self.quality)]:
            if value is not None and (value.shape!=(b,n) or value.device!=p.device or not bool(torch.isfinite(value).all()) or bool(((value<0)|(value>1)).any())):
                raise ValueError(f'{name} must be finite BxN in [0,1]')
        if self.quality is not None and space.quality_source=='none':raise ValueError('Quality supplied without source/calibration metadata')
        return self

    def boundaries(self):
        self.validate();b,_,k=self.probabilities.shape;h,w=self.grid_metadata.feature_hw
        p=self.probabilities.reshape(b,h,w,k);a=(self.valid_mask&self.available_mask).reshape(b,h,w)
        hm=a[:,:,:-1]&a[:,:,1:];vm=a[:,:-1]&a[:,1:]
        return EdgeBoundary(js_divergence(p[:,:,:-1],p[:,:,1:])/math.log(2)*hm,
            js_divergence(p[:,:-1],p[:,1:])/math.log(2)*vm,hm,vm)


class SemanticProvider(Protocol):
    def forward_single(self,modality:str,feature:torch.Tensor,input_grid:GridMetadata,validity:GridValidity,
                       *,binding:ImageBinding|None=None)->SemanticOutput: ...


class FeatureAdapter(nn.Module):
    def __init__(self,in_channels):
        super().__init__();self.in_channels=in_channels

    def forward(self,feature,input_grid,target_grid):
        if feature.ndim!=4 or feature.shape[1]!=self.in_channels:raise ValueError('Semantic feature adapter channel/shape mismatch')
        return align_features(feature,input_grid,target_grid)


class SemanticHead(nn.Module):
    def __init__(self,in_channels,hidden,embedding_dim,groups):
        super().__init__()
        if min(in_channels,hidden,embedding_dim,groups)<1 or hidden%groups:raise ValueError('Positive dimensions and hidden divisible by GroupNorm groups required')
        self.layers=nn.Sequential(nn.Conv2d(in_channels,hidden,3,padding=1),nn.GroupNorm(groups,hidden),nn.GELU(),
            nn.Conv2d(hidden,hidden,3,padding=1),nn.GroupNorm(groups,hidden),nn.GELU(),nn.Conv2d(hidden,embedding_dim,1))

    def forward(self,feature):return self.layers(feature)


class PrototypeBank(nn.Module):
    def __init__(self,k,embedding_dim,temperature=.1,epsilon=1e-8,prototype_dropout=0.):
        super().__init__()
        if not math.isfinite(temperature) or temperature<=0 or not 0<epsilon<1 or not 0<=prototype_dropout<1:
            raise ValueError('Positive temperature/epsilon and dropout in [0,1) required')
        self.prototypes=nn.Parameter(torch.randn(k,embedding_dim)*.02)
        self.register_buffer('temperature',torch.tensor(float(temperature)))
        self.epsilon=epsilon;self.prototype_dropout=prototype_dropout

    def distributions(self,embeddings):
        if embeddings.ndim<2 or embeddings.shape[-1]!=self.prototypes.shape[-1] or not embeddings.is_floating_point():
            raise ValueError('Prototype assignment expects floating [...,embedding_dim]')
        if not bool(torch.isfinite(embeddings).all()) or not bool(torch.isfinite(self.prototypes).all()):raise ValueError('Nonfinite embeddings/prototypes')
        if not bool(torch.isfinite(self.temperature)) or not bool(self.temperature>0):raise ValueError('Prototype temperature must remain positive and finite')
        embeddings=embeddings.float();weights=self.prototypes.float()
        normalized=F.normalize(embeddings,dim=-1,eps=self.epsilon)
        prototypes=F.normalize(weights,dim=-1,eps=self.epsilon)
        usable=(embeddings.norm(dim=-1)>self.epsilon)&(weights.norm(dim=-1)>self.epsilon).any()
        logits=normalized@prototypes.T/self.temperature
        # Pair consistency always uses this distribution, never stochastic masks.
        # No other image or pair state enters this single-image computation.
        clean=logits.softmax(-1)
        if self.training and self.prototype_dropout:
            keep=torch.rand(len(weights),device=weights.device)>=self.prototype_dropout
            if not bool(keep.any()):keep[0]=True
            logits=logits.masked_fill(~keep,-torch.inf)
        probabilities=logits.softmax(-1) if self.training and self.prototype_dropout else clean
        return probabilities,normalized,usable,clean

    def forward(self,embeddings):
        probabilities,normalized,usable,_=self.distributions(embeddings)
        return probabilities,normalized,usable


class DualBranchProvider(nn.Module):
    def __init__(self,space:SemanticSpace,*,in_channels=64,hidden=16,embedding_dim=8,groups=4,
                 temperature=.1,prototype_dropout=0.):
        super().__init__();self.space=space
        if prototype_dropout and space.mode!='latent_topics':raise ValueError('Prototype dropout is opt-in for latent_topics only')
        self.adapter=FeatureAdapter(in_channels)
        self.heads=nn.ModuleDict({m:SemanticHead(in_channels,hidden,embedding_dim,groups) for m in ['optical','sar']})
        # Exactly ONE registered bank. Heads have no prototype references/duplicates.
        self.prototype_bank=PrototypeBank(space.k,embedding_dim,temperature,prototype_dropout=prototype_dropout)
        self.configuration=dict(in_channels=in_channels,hidden=hidden,embedding_dim=embedding_dim,groups=groups,
            temperature=temperature,prototype_dropout=prototype_dropout)

    def get_extra_state(self):return dict(semantic_space=asdict(self.space),configuration=self.configuration)

    def set_extra_state(self,state):
        if state!=self.get_extra_state():raise ValueError('Checkpoint semantic space/classes/initialization/config incompatible; explicit conversion required')

    def load_state_dict(self,state_dict,strict=True,assign=False):
        if state_dict.get('_extra_state')!=self.get_extra_state():raise ValueError('Checkpoint semantic space mismatch before parameter loading')
        return super().load_state_dict(state_dict,strict=strict,assign=assign)

    def forward_single(self,modality,feature,input_grid,validity,*,binding=None):
        if modality not in self.heads:raise ValueError('Semantic modality must be optical or sar')
        if binding is not None:binding.check_request(modality,len(feature))
        if validity.metadata.image_hw!=input_grid.image_hw:raise ValueError('Provider image/grid mismatch')
        x=self.adapter(feature,input_grid,validity.metadata)
        if x.shape[0]!=validity.valid_mask.shape[0] or x.device!=validity.valid_mask.device:raise ValueError('Provider batch/device mismatch')
        # Prevent invalid feature values leaking through convolution into valid cells.
        x=x*validity.valid_mask[:,None]
        embeddings=self.heads[modality](x).flatten(2).transpose(1,2)
        p,e,usable,clean=self.prototype_bank.distributions(embeddings)
        valid=validity.valid_mask.flatten(1);available=valid&usable
        dropout_applied=bool(self.training and self.prototype_bank.prototype_dropout)
        p=torch.where(available[:,:,None],p,0.)
        clean=torch.where(available[:,:,None],clean,0.) if dropout_applied else p
        e=torch.where(valid[:,:,None],e,0.)
        entropy=-(p*p.clamp_min(torch.finfo(p.dtype).tiny).log()).sum(-1)/math.log(self.space.k)
        entropy=torch.where(available,entropy.clamp(0,1),torch.ones_like(entropy))
        return SemanticOutput(p,e,available,valid,validity.metadata,self.space,entropy,
            consistency_probabilities=clean,
            prototype_dropout_applied=dropout_applied,
            image_binding=binding).validate()


class PrecomputedProvider:
    def __init__(self,expected_space:SemanticSpace,output:SemanticOutput|None=None):
        self.expected_space=expected_space;self.output=output

    def forward_single(self,modality,feature,input_grid,validity,*,binding=None):
        if modality not in ('optical','sar'):raise ValueError('Unknown precomputed modality')
        if self.output is None:raise ValueError('Bind a single-image precomputed output before calling forward_single')
        if binding is None:raise ValueError('Precomputed semantics require explicit sample/modality/preprocessing binding')
        binding.check_request(modality,len(validity.valid_mask))
        return self.provide(self.output,validity.metadata,validity.valid_mask,binding=binding)

    def provide(self,output:SemanticOutput,expected_grid:GridMetadata,expected_valid_mask,*,binding:ImageBinding):
        if output.image_binding is None or output.image_binding!=binding:
            raise ValueError('Precomputed sample/modality/preprocessing/content binding mismatch')
        binding.check_request(binding.modality,len(expected_valid_mask))
        if output.semantic_space_metadata!=self.expected_space:raise ValueError('Precomputed semantic space/classes/version/checkpoint identity mismatch')
        if output.grid_metadata!=expected_grid:raise ValueError('Precomputed semantic coordinate/grid metadata mismatch')
        output.validate()
        if not torch.equal(output.valid_mask,expected_valid_mask.flatten(1)):raise ValueError('Precomputed validity differs from requested image validity')
        return output


class SyntheticProvider(PrecomputedProvider):
    """Explicit test-only probability source. Never provides real semantic evidence."""
    def __init__(self,space):
        if space.mode!='synthetic_test':raise ValueError('Synthetic provider requires synthetic_test metadata')
        super().__init__(space)

    def provide_probabilities(self,probabilities,grid,valid_mask,available_mask=None,*,binding:ImageBinding):
        valid=valid_mask.flatten(1)
        available=valid if available_mask is None else available_mask.flatten(1)
        p=probabilities
        if p.ndim==4:
            if p.shape[1:3]!=grid.feature_hw:raise ValueError('Synthetic probability spatial grid mismatch')
            p=p.flatten(1,2)
        output=SemanticOutput(p,p,available,valid,grid,self.expected_space,image_binding=binding)
        return self.provide(output,grid,valid,binding=binding)

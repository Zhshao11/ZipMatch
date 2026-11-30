"""Opt-in module-one wrapper; no implicit semantic choice or matching training."""
from dataclasses import dataclass
from torch import nn
from ..identity import OriginalFeatureReference
from ..representation_matching import RepresentationMatcher,correlate_representations
from .grid import GridMetadata,align_validity
from .compression import CompressionConfig,LocalCompressor
from .semantic import PrecomputedProvider,image_content_hashes


@dataclass(frozen=True)
class ModuleOneConfig:
    enabled: bool = False
    optical: CompressionConfig = CompressionConfig('identity',1024)
    sar: CompressionConfig = CompressionConfig('identity',1024)
    coverage_rule: str = 'coverage_threshold'
    coverage_threshold: float = .999


class ModuleOneMatcher(nn.Module):
    """Existing matching backbone frozen/eval; only opt-in provider is trainable.

    Precomputed providers can be supplied separately for each side. A shared
    DualBranchProvider is registered only once, preserving one prototype bank.
    Non-identity output only supports representative association this round.
    """
    def __init__(self,matching_config,config=ModuleOneConfig(),semantic_provider=None,*,sar_provider=None,check_mode='normal'):
        super().__init__();self.config=config
        self.matcher=RepresentationMatcher(matching_config,check_mode=check_mode).eval().requires_grad_(False)
        self.semantic_provider=semantic_provider
        self.sar_provider=None if sar_provider is semantic_provider else sar_provider
        self.compressors=(LocalCompressor(config.optical),LocalCompressor(config.sar))

    def train(self,mode=True):
        super().train(mode);self.matcher.eval();return self

    def forward(self,optical,sar_aug,optical_valid_mask,sar_aug_valid_mask,*,image_bindings=None):
        cfg=self.config
        if not cfg.enabled or (cfg.optical.mode==cfg.sar.mode=='identity'):
            # Exactly v2: do not run a semantic head on a no-compression path.
            return self.matcher(optical,sar_aug,optical_valid_mask,sar_aug_valid_mask)
        if image_bindings is not None:
            if len(image_bindings)!=2:raise ValueError('Expected optical and SAR image bindings')
            for image,modality,binding in zip([optical,sar_aug],['optical','sar'],image_bindings):
                binding.check_request(modality,len(image))
                if binding.input_sha256 and image_content_hashes(image)!=binding.input_sha256:
                    raise ValueError('Image content hash differs from declared semantic binding')
        if cfg.optical.mode==cfg.sar.mode=='semantic' and isinstance(self.semantic_provider,PrecomputedProvider) and self.sar_provider is None:
            raise ValueError('Precomputed optical cache cannot be shared implicitly with SAR; bind an explicit SAR provider')
        features=self.matcher.encode(optical,sar_aug,optical_valid_mask,sar_aug_valid_mask)
        reps=[];semantics=[];results=[];validities=[]
        for idx,(side,modality,pixels,spec) in enumerate([
            ('optical','optical',optical_valid_mask,cfg.optical),('sar','sar',sar_aug_valid_mask,cfg.sar)]):
            grid=GridMetadata.native(tuple(pixels.shape[-2:]),tuple(features[side+'_coarse'].shape[-2:]))
            validity=align_validity(pixels,grid,rule=cfg.coverage_rule,threshold=cfg.coverage_threshold)
            fine_grid=GridMetadata.native(grid.image_hw,tuple(features[side+'_fine'].shape[-2:]))
            ref=OriginalFeatureReference(features[side+'_descriptors'],features[side+'_fine'],
                grid.coordinates(pixels),fine_grid.coordinates(pixels))
            semantic=None
            if spec.mode=='semantic':
                provider=self.sar_provider if idx==1 and self.sar_provider is not None else self.semantic_provider
                if provider is None:raise ValueError('Semantic mode requires an explicitly configured provider for this image')
                binding=None if image_bindings is None else image_bindings[idx]
                semantic=provider.forward_single(modality,features[side+'_coarse'],grid,validity,binding=binding)
            result=self.compressors[idx](ref,validity.valid_mask,semantic)
            reps.append(result.representation);semantics.append(semantic);results.append(result);validities.append(validity)
        output=correlate_representations(*reps,self.matcher.log_temperature,self.matcher.no_match,self.matcher.check_mode)
        return dict(**features,**output,semantic_outputs=tuple(semantics),compression_results=tuple(results),grid_validities=tuple(validities))

    def associate(self,output,index):return self.matcher.associate(output,index)

    def localize(self,output,associations):return self.matcher.localize(output,associations)

    def matching_loss(self,*args,**kwargs):
        raise NotImplementedError('Module-one semantic losses are separate; compressed matching training remains forbidden. Use the frozen identity bridge only on identity outputs.')

    def predict(self,optical,sar_aug,optical_valid_mask,sar_aug_valid_mask):
        if not self.config.enabled or (self.config.optical.mode==self.config.sar.mode=='identity'):
            return self.matcher.predict(optical,sar_aug,optical_valid_mask,sar_aug_valid_mask)
        raise NotImplementedError('No common multi-member localizer: use forward/associate only, never fit representative anchors as precise matches')

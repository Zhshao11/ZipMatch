"""Opt-in, frozen nonsemantic A0/A1/B/C inference. Old training guards untouched."""
import time
from types import SimpleNamespace
import torch
from torch import nn
import torch.nn.functional as F
from ..t02.model import B0Full
from ..t05 import UniformB0
from ..representation_matching import RepresentationMatcher,correlate_representations
from ..identity import OriginalFeatureReference,Coordinates
from .semantic import ImageBinding,image_content_hashes
from .minimal_bucket import BucketBuilder,IdentityPackBuilder
from .recovery import RecoveryConfig,select_support_pairs,recover_members,localize_member_pairs

class FrozenRecoveryMatcher(nn.Module):
    def __init__(self,matching_config,path='B',check_mode='normal',recovery_config=RecoveryConfig()):
        super().__init__()
        if path not in ('A0','A1','B','C') or check_mode not in ('normal','strict'):raise ValueError('Unknown frozen inference path/check mode')
        self.path=path;self.check_mode=check_mode;self.recovery_config=recovery_config
        self.matcher=(B0Full(matching_config) if path=='A0' else RepresentationMatcher(matching_config,check_mode=check_mode)).eval().requires_grad_(False)
        self.builders=(IdentityPackBuilder(),IdentityPackBuilder()) if path=='A1' else (BucketBuilder(),BucketBuilder())

    def train(self,mode=True):
        super().train(False)
        self.matcher.eval()
        if mode:raise RuntimeError('Recovery research entry is frozen inference only; compressed matching training remains forbidden')
        return self

    def matching_loss(self,*args,**kwargs):raise NotImplementedError('No nonidentity matching training in this inference entry')

    def load_frozen_state(self,state):self.matcher.load_state_dict(state,strict=True);return self

    @torch.inference_mode()
    def forward(self,optical,sar,optical_mask,sar_mask,*,image_bindings,profile=False,trace=False):
        if len(image_bindings)!=2:raise ValueError('Explicit per-side image bindings required')
        if tuple(optical.shape[1:])!=(3,256,256) or tuple(sar.shape[1:])!=(1,256,256):raise ValueError('Frozen native matcher requires optical Bx3x256x256 and SAR Bx1x256x256')
        if optical.shape[0]!=1 or sar.shape[0]!=1:raise ValueError('This inference/evaluation entry uses batch1; pack builders support fixed-grid batches separately')
        for image,mask,binding,modality in zip([optical,sar],[optical_mask,sar_mask],image_bindings,['optical','sar']):
            binding.check_request(modality,len(image))
            if mask.dtype!=torch.bool or mask.shape!=(len(image),*image.shape[-2:]):raise ValueError('Boolean input-image validity mask required')
            if not binding.input_sha256 or image_content_hashes(image)!=binding.input_sha256:raise ValueError('Actual input image hash differs from binding')
        if any(p.requires_grad for p in self.parameters()) or any(m.training for m in self.matcher.modules()):raise RuntimeError('Matcher parameters/BN must remain frozen eval')
        stages={}
        def stage(name,fn):
            if profile and optical.is_cuda:torch.cuda.synchronize(optical.device)
            start=time.perf_counter();value=fn()
            if profile and optical.is_cuda:torch.cuda.synchronize(optical.device)
            if profile:stages[name]=(time.perf_counter()-start)*1000
            return value
        if self.path=='A0':
            if profile:
                # Isolated staged diagnostic: reuse full-budget functions with
                # identical operations/weights. Primary timing always calls original predict.
                features=stage('feature_extraction',lambda:UniformB0.encode(self.matcher,optical,sar,optical_mask,sar_mask))
                proxy=SimpleNamespace(k=1024,log_temperature=self.matcher.log_temperature,no_match=self.matcher.no_match)
                coarse=stage('representative_correlation',lambda:UniformB0.correlate(proxy,features))
                so,ta,score=stage('representative_decode',lambda:self.matcher.coarse_matches(coarse,0))
                local=stage('common_frozen_refinement',lambda:self.matcher.local(features['optical_fine'],features['sar_fine'],so,ta,optical_mask,sar_mask))
                valid=local.get('valid',torch.ones(len(so),dtype=torch.bool,device=so.device))
                pred=dict(source=so[valid],target=local['target'][valid],score=score[valid],coarse_target=ta[valid])
            else:pred=self.matcher.predict(optical,sar,optical_mask,sar_mask)[0]
            n=len(pred['source']);device=optical.device
            source_cells=((pred['source']-3.5)/8).long();target_cells=((pred['coarse_target']-3.5)/8).long()
            source_ids=source_cells[:,1]*32+source_cells[:,0];target_ids=target_cells[:,1]*32+target_cells[:,0]
            return dict(source=pred['source'],target=pred['target'],score=pred['score'],coarse_source=pred['source'],coarse_target=pred['coarse_target'],
                source_member_ids=source_ids,target_member_ids=target_ids,source_representative_ids=source_ids,target_representative_ids=target_ids,
                representative_scores=pred['score'],member_scores=torch.full((n,),float('nan'),device=device),refined_valid=torch.ones(n,dtype=torch.bool,device=device),
                association_ids=torch.arange(n,device=device),candidate_domains_source=source_ids,candidate_domains_target=target_ids,
                    counts=dict(raw_positions=[1024,1024],representative_slots=[1024,1024],valid_representatives=[int((F.avg_pool2d(m[:,None].float(),8,8)>.999).sum()) for m in [optical_mask,sar_mask]],
                    representative_correlation_shape=[1,1024,1024],representative_correlation_elements=1024*1024,support_candidates_admitted=n,enter_refinement=n,refinement_calls=int(n>0),final_pairs=n,
                    admitted_member_comparisons=0,actual_local_correlation_elements=0,historical_coarse_candidates=n),
                rejection_reasons={},path='A0',incomplete_diagnostic=False,stage_ms=stages,image_bindings=image_bindings)
        features=stage('feature_extraction',lambda:self.matcher.encode(optical,sar,optical_mask,sar_mask))
        def construct():
            packs=[]
            for side,mask,builder in zip(['optical','sar'],[optical_mask,sar_mask],self.builders):
                h,w=features[side+'_coarse_mask'].shape[-2:]
                ref=OriginalFeatureReference(features[side+'_descriptors'],features[side+'_fine'],
                    Coordinates.native(tuple(mask.shape[-2:]),(h,w),mask),
                    Coordinates.native(tuple(mask.shape[-2:]),tuple(features[side+'_fine'].shape[-2:]),mask))
                packs.append(builder.build(ref,features[side+'_coarse_mask'],self.check_mode,profile=profile))
            return packs
        packs=stage('representation_and_CSR_construction',construct);ro,rs=[p.representation for p in packs]
        if profile:
            for side,pack in zip(['optical','sar'],packs):
                stages.update({side+'_'+k:v for k,v in pack.build_ms.items()})
        output=stage('representative_correlation',lambda:correlate_representations(ro,rs,self.matcher.log_temperature,self.matcher.no_match,self.check_mode))
        associations=stage('representative_decode',lambda:self.matcher.associate(output,0))
        selected=stage('support_selection_and_budget',lambda:select_support_pairs(*packs,associations,self.recovery_config,self.check_mode))
        chosen,counts=selected
        common=dict(raw_positions=[ro.support.original_count,rs.support.original_count],representative_slots=[ro.budget,rs.budget],
            valid_representatives=[int(ro.representative_valid_mask.sum()),int(rs.representative_valid_mask.sum())],
            representative_correlation_shape=list(output['coarse_correlation'].shape),
            representative_correlation_elements=output['coarse_correlation'].numel(),
            zero_mean_fallbacks=[p.zero_mean_fallbacks for p in packs],all_zero_groups=[p.all_zero_groups for p in packs])
        if self.path=='C':
            so=ro.representative_anchors[0,associations.source_ids[chosen]];ta=rs.representative_anchors[0,associations.target_ids[chosen]]
            n=len(so);ids=torch.full((n,),-1,dtype=torch.long,device=so.device)
            counts.update(common,enter_refinement=0,refinement_calls=0,final_pairs=n,actual_local_correlation_elements=0)
            result=dict(source=ro.original_feature_reference.coarse_coordinates.image_to_original(so),target=rs.original_feature_reference.coarse_coordinates.image_to_original(ta),
                score=associations.scores[chosen],coarse_source=so,coarse_target=ta,source_member_ids=ids,target_member_ids=ids,
                source_representative_ids=associations.source_ids[chosen],target_representative_ids=associations.target_ids[chosen],
                member_scores=torch.full((n,),float('nan'),device=so.device),representative_scores=associations.scores[chosen],
                refined_valid=torch.zeros(n,dtype=torch.bool,device=so.device),association_ids=associations.association_ids[chosen],
                rejection_reasons={'recovery_and_refinement_skipped_diagnostic':n},incomplete_diagnostic=True)
        else:
            recovered=stage('support_read_and_local_member_correlation_selection',lambda:recover_members(*packs,associations,self.recovery_config,self.check_mode,selected,profile=profile))
            if profile:stages.update(recovered.stage_ms)
            localized=stage('common_frozen_refinement',lambda:localize_member_pairs(self.matcher.local,*packs,recovered,0))
            valid=localized['valid'];counts=recovered.diagnostics
            counts.update(common,refinement_calls=int(counts['enter_refinement']>0),refinement_invalid=int((~valid).sum()),final_pairs=int(valid.sum()))
            result={k:value[valid] for k,value in localized.items() if k!='valid'}
            result.update(source=ro.original_feature_reference.coarse_coordinates.image_to_original(localized['source'][valid]),
                target=rs.original_feature_reference.coarse_coordinates.image_to_original(localized['target'][valid]),
                score=localized['member_scores'][valid],coarse_source=localized['source'][valid],refined_valid=valid[valid],
                rejection_reasons={k:counts[k] for k in ['invalid_support_candidates','empty_support_domains','negative_or_zero_norm_rejected',
                    'duplicate_pairs_removed','source_or_target_conflicts_removed','k_rep_truncated','e_max_truncated','c_max_truncated','p_max_truncated','f_max_truncated','refinement_invalid']},
                incomplete_diagnostic=False)
            if trace:result['all_refinement_inputs_and_outputs']=localized
        result.update(path=self.path,stage_ms=stages,counts=counts,image_bindings=image_bindings,
            candidate_domains_source=associations.source_ids[chosen],candidate_domains_target=associations.target_ids[chosen])
        if trace:result.update(packs=packs,associations=associations)
        return result

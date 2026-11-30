"""Semantic prediction training versus hard compression and offline metrics.

This module validates an explicitly selected recipe; it contains no optimizer,
new objective, teacher, matching training, or estimator for discrete grouping.
"""
from dataclasses import dataclass,asdict
import hashlib
import math
import torch
from .semantic import SemanticSpace


def tensor_digest(tensor):
    h=hashlib.sha256();h.update(str(tensor.dtype).encode());h.update(str(tuple(tensor.shape)).encode())
    h.update(tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


@dataclass(frozen=True)
class PairSupport:
    """External evidence bound to actual outputs, member IDs and reliability mask.

    Metadata records the caller's evidence, not an automatic physical-truth proof.
    Real support requires both image bindings and a versioned evidence artifact.
    Synthetic evidence is test-only and cannot authorize formal semantic training.
    """
    source_kind: str
    source_id: str
    source_version: str
    evidence_sha256: str
    channel_alignment_evidence: str
    coordinate_transform: str
    valid_region_rule: str
    mask_generation_rule: str
    semantic_space: object
    optical_grid: object
    sar_grid: object
    optical_binding: object
    sar_binding: object
    pairs_sha256: str
    mask_sha256: str
    test_only: bool = False

    @classmethod
    def declare(cls,optical,sar,pairs,mask,*,source_kind,source_id,source_version,evidence_sha256,
                channel_alignment_evidence,coordinate_transform,valid_region_rule,mask_generation_rule,test_only=False):
        support=cls(source_kind,source_id,source_version,evidence_sha256,channel_alignment_evidence,
            coordinate_transform,valid_region_rule,mask_generation_rule,optical.semantic_space_metadata,
            optical.grid_metadata,sar.grid_metadata,optical.image_binding,sar.image_binding,
            tensor_digest(pairs),tensor_digest(mask),test_only)
        support.validate(optical,sar,pairs,mask)
        return support

    @classmethod
    def synthetic_fixture(cls,optical,sar,pairs,mask,*,case_id):
        return cls.declare(optical,sar,pairs,mask,source_kind='synthetic_fixture',source_id=case_id,
            source_version='fixture-v1',evidence_sha256=hashlib.sha256(case_id.encode()).hexdigest(),
            channel_alignment_evidence='synthetic fixture defines common channel order; no target-domain claim',
            coordinate_transform='explicitly enumerated fixture original-member ID pairs',
            valid_region_rule='fixture masks intersect both outputs valid and available',
            mask_generation_rule='explicitly authored reliable fixture subset; no inferred real correspondences',test_only=True)

    def validate(self,optical,sar,pairs,mask):
        for name in ['source_id','source_version','channel_alignment_evidence','coordinate_transform','valid_region_rule','mask_generation_rule']:
            if not isinstance(getattr(self,name),str) or not getattr(self,name).strip():raise ValueError('Pair support missing '+name)
        if self.source_kind not in ('audited_correspondences','verified_control_points','synthetic_fixture'):
            raise ValueError('Pair support must be reliable evidence, not same coordinates/cell/group IDs or geometry alone')
        if not isinstance(self.evidence_sha256,str) or len(self.evidence_sha256)!=64 or any(c not in '0123456789abcdef' for c in self.evidence_sha256):
            raise ValueError('Pair support requires a versioned evidence SHA256')
        if self.source_kind=='synthetic_fixture' and not self.test_only:
            raise ValueError('Synthetic pair evidence must be marked test-only')
        if self.semantic_space!=optical.semantic_space_metadata or self.semantic_space!=sar.semantic_space_metadata:
            raise ValueError('Pair support channels/semantic space identity mismatch')
        if (self.optical_grid,self.sar_grid)!=(optical.grid_metadata,sar.grid_metadata):raise ValueError('Pair support grid/coordinate frame changed')
        if (self.optical_binding,self.sar_binding)!=(optical.image_binding,sar.image_binding):raise ValueError('Pair support image identity changed')
        if not self.test_only:
            for modality,output in [('optical',optical),('sar',sar)]:
                if output.image_binding is None:raise ValueError('Real pair support needs both image bindings')
                output.image_binding.check_request(modality,len(output.probabilities))
            if self.semantic_space.mode=='synthetic_test':raise ValueError('Synthetic channels cannot be real semantic pair evidence')
        if pairs.ndim!=3 or pairs.shape[-1]!=2 or pairs.dtype!=torch.long:
            raise ValueError('Reliable pair indices must be int64 BxLx2')
        if mask.shape!=pairs.shape[:2] or mask.dtype!=torch.bool or mask.device!=pairs.device:
            raise ValueError('Reliable pair mask must be explicit boolean BxL on pair device')
        if tensor_digest(pairs)!=self.pairs_sha256 or tensor_digest(mask)!=self.mask_sha256:
            raise ValueError('Pair IDs or reliability mask differ from bound evidence')
        b=pairs.shape[0]
        if b!=len(optical.probabilities) or b!=len(sar.probabilities):raise ValueError('Pair support batch mismatch')
        for side,output in enumerate([optical,sar]):
            if output.probabilities.device!=pairs.device:raise ValueError('Pair support output device mismatch')
            ids=pairs[...,side];n=output.probabilities.shape[1]
            if bool((mask&((ids<0)|(ids>=n))).any()):raise ValueError('Reliable pair member ID out of bounds')
            safe=ids.clamp(0,n-1);bi=torch.arange(b,device=pairs.device)[:,None]
            if bool((mask&~(output.valid_mask[bi,safe]&output.available_mask[bi,safe])).any()):
                raise ValueError('Reliable pair mask selects invalid or unavailable semantic region')

    def record(self):
        return dict(source_kind=self.source_kind,source_id=self.source_id,source_version=self.source_version,
            evidence_sha256=self.evidence_sha256,channel_alignment_evidence=self.channel_alignment_evidence,
            coordinate_transform=self.coordinate_transform,valid_region_rule=self.valid_region_rule,
            mask_generation_rule=self.mask_generation_rule,pairs_sha256=self.pairs_sha256,
            mask_sha256=self.mask_sha256,test_only=self.test_only,
            semantic_space=asdict(self.semantic_space),optical_grid=asdict(self.optical_grid),sar_grid=asdict(self.sar_grid),
            optical_binding=None if self.optical_binding is None else asdict(self.optical_binding),
            sar_binding=None if self.sar_binding is None else asdict(self.sar_binding))


SOURCE_MODES=('unselected','precomputed','frozen_online','trainable_head')
OFFLINE_METRICS={'representative_fidelity','member_to_representative_distance','semantic_distribution_fidelity',
    'representative_variance','support_coverage','module_latency'}
TRAINING_COMPONENTS={'class_ce','paired_js','embedding_contrast','batch_occupancy','embedding_variance'}


def validate_contract(config):
    """Return readiness; unresolved research choices are not gradient failures."""
    if not isinstance(config,dict):raise ValueError('Semantic training contract must be an object')
    mode=config.get('source_mode')
    if mode not in SOURCE_MODES:raise ValueError('Unknown semantic source mode')
    if config.get('compression_selection')!='hard_rules' or config.get('fidelity_role')!='offline_metric':
        raise ValueError('Current contract requires unchanged hard rules and offline fidelity')
    if config.get('cell_hw')!=[4,4] or config.get('representative_budgets')!=[256,128]:
        raise ValueError('This contract freezes 4x4 cells and current 256/128 budgets')
    js=config.get('pair_js',{})
    if not isinstance(js,dict):raise ValueError('pair_js must be an explicit configuration object')
    if type(js.get('enabled'))!=bool:raise ValueError('Explicit pair_js.enabled boolean required')
    if js['enabled'] and (js.get('distribution')!='pre_dropout' or not js.get('reliable_support_required')):
        raise ValueError('JS requires pre-dropout distributions and explicit reliable support')
    losses=config.get('losses',[])
    if not isinstance(losses,list):raise ValueError('losses must be a list')
    for loss in losses:
        if not isinstance(loss,dict):raise ValueError('Each selected loss needs name/role/weight')
        if loss.get('name') in OFFLINE_METRICS or loss.get('role')!='training_loss':raise ValueError('Offline metrics cannot be training objectives')
        if loss.get('name') not in TRAINING_COMPONENTS:raise ValueError('Unknown/unimplemented M1 training loss (distillation recipe is not implemented)')
        if type(loss.get('weight')) not in (int,float) or not math.isfinite(loss['weight']) or loss['weight']<=0:
            raise ValueError('Selected training losses need finite positive weights')
    names={loss['name'] for loss in losses}
    if len(names)!=len(losses):raise ValueError('Duplicate training loss selection')
    if ('paired_js' in names)!=js['enabled']:raise ValueError('JS loss selection and enable switch disagree')
    if mode!='trainable_head' and losses:raise ValueError('Nontrainable source mode is inference/offline only')
    space=None
    if config.get('semantic_space') is not None:
        values=dict(config['semantic_space'])
        values['class_names']=tuple(values.get('class_names',()))
        values['label_map']=tuple(tuple(p) for p in values.get('label_map',()))
        space=SemanticSpace(**values)
    missing=[]
    if mode=='unselected':missing.append('FORMAL_SEMANTIC_SOURCE_MODE_UNSELECTED')
    if space is None:missing.append('CHANNEL_MEANING_AND_SPACE_UNSELECTED')
    if space is not None and space.mode=='synthetic_test':missing.append('SYNTHETIC_SPACE_IS_NOT_FORMAL_SEMANTIC_SUPERVISION')
    artifact=config.get('source_artifact')
    if artifact is not None:
        if not isinstance(artifact,dict) or not artifact.get('source_id') or not artifact.get('preprocessing_id') or not artifact.get('modalities'):
            raise ValueError('Source artifact must declare source, preprocessing and modality applicability')
        digest=artifact.get('sha256','')
        if not isinstance(digest,str) or len(digest)!=64 or any(c not in '0123456789abcdef' for c in digest):
            raise ValueError('Source artifact SHA256 is invalid')
        if set(artifact['modalities'])-{'optical','sar'}:raise ValueError('Unsupported source modality')
    if mode in ('precomputed','frozen_online') and artifact is None:
        missing.append('VERSIONED_SOURCE_ARTIFACT_AND_MODALITY_MAPPING_MISSING')
    if mode=='trainable_head':
        primary=names-{'paired_js','batch_occupancy','embedding_variance'}
        if not primary:missing.append('PRIMARY_SEMANTIC_SUPERVISION_OR_APPROVED_OBJECTIVE_MISSING')
        if 'class_ce' in names and (space is None or space.mode!='explicit_classes'):
            raise ValueError('class_ce requires explicitly defined class semantics')
        if primary:
            supervision=config.get('supervision') or {}
            if not isinstance(supervision,dict):raise ValueError('Supervision must declare a source/mask object')
            if not supervision.get('source_id') or not supervision.get('mask_rule') or not supervision.get('artifact_sha256') or not supervision.get('modalities'):
                missing.append('SEMANTIC_SUPERVISION_SOURCE_MAPPING_AND_MASK_MISSING')
            else:
                digest=supervision['artifact_sha256']
                if not isinstance(digest,str) or len(digest)!=64 or any(c not in '0123456789abcdef' for c in digest):raise ValueError('Supervision artifact SHA256 is invalid')
                if set(supervision['modalities'])-{'optical','sar'}:raise ValueError('Supervision modality is invalid')
    if js['enabled'] and not js.get('support_manifest'):missing.append('RELIABLE_PAIR_SUPPORT_MANIFEST_MISSING')
    if config.get('example_only',False):missing.append('CONFIGURATION_IS_REVIEW_EXAMPLE_ONLY')
    approved=config.get('researcher_approved',False)
    if mode=='trainable_head' and not approved:missing.append('SEMANTIC_RECIPE_NOT_APPROVED')
    return dict(contract_valid=True,source_mode=mode,
        execution_kind='unselected' if mode=='unselected' else 'semantic_prediction_training' if mode=='trainable_head' else 'inference_and_offline_only',
        offline_fidelity_requires_gradient=False,learnable_compression_selection_implemented=False,
        semantic_training_ready=bool(mode=='trainable_head' and not missing),
        pair_js_status='enabled_requires_verified_support' if js['enabled'] else 'disabled_not_validated',
        missing=missing,production_training_allowed=False,
        note='No operational formal trainer in this contract-only turn; readiness does not start training')


def require_training_ready(config):
    result=validate_contract(config)
    if not result['semantic_training_ready']:
        raise ValueError('Semantic training prohibited: '+('; '.join(result['missing']) or 'mode is inference/offline only'))
    return result


@dataclass
class GradientObservation:
    name: str
    role: str  # training_loss / offline_metric / disabled
    value: torch.Tensor | None
    expected_prefixes: tuple[str,...] = ()
    effective_count: int = 0


def audit_gradient_roles(model,observations,protected_prefixes=('matcher.',)):
    """No updates. Offline values need no graph; training components need paths.

    A connected zero gradient at an optimum is recorded, not confused with a
    missing graph. Empty supervision is skipped, never counted as effective training.
    """
    named=list(model.named_parameters());active=[(n,p) for n,p in named if p.requires_grad]
    errors=[];records=[]
    for name,p in named:
        if any(name.startswith(prefix) for prefix in protected_prefixes) and (p.requires_grad or p.grad is not None):
            errors.append('PROTECTED_PARAMETER_TRAINABLE_OR_HAS_GRAD:'+name)
    effective=0
    for item in observations:
        if item.role not in ('training_loss','offline_metric','disabled'):raise ValueError('Unknown audit loss role')
        if item.name in OFFLINE_METRICS and item.role!='offline_metric':raise ValueError('Fidelity/representation metrics are offline-only')
        record=dict(name=item.name,role=item.role,effective_count=item.effective_count)
        if item.role in ('offline_metric','disabled'):
            record.update(status='allowed_without_gradient' if item.role=='offline_metric' else 'disabled_not_validated',
                requires_grad=None if item.value is None else item.value.requires_grad)
            if item.role=='offline_metric' and item.value is not None and not bool(torch.isfinite(item.value).all()):
                errors.append('NONFINITE_OFFLINE_METRIC:'+item.name)
        elif item.effective_count<=0:
            record.update(status='skipped_empty_supervision',requires_grad=None if item.value is None else item.value.requires_grad)
        else:
            effective+=1
            if not item.expected_prefixes:raise ValueError('Training loss must declare intended parameter prefixes')
            if not active or item.value is None or item.value.ndim!=0 or not bool(torch.isfinite(item.value)) or not item.value.requires_grad:
                errors.append('TRAINING_LOSS_MISSING_FINITE_GRAPH:'+item.name);record['status']='failed'
            else:
                grads=torch.autograd.grad(item.value,[p for _,p in active],retain_graph=True,allow_unused=True)
                paths={name:dict(connected=g is not None,norm=float(g.detach().norm()) if g is not None else None,
                    finite=bool(torch.isfinite(g).all()) if g is not None else None) for (name,p),g in zip(active,grads)}
                for prefix in item.expected_prefixes:
                    if not any(name.startswith(prefix) and v['connected'] for name,v in paths.items()):errors.append('EXPECTED_GRADIENT_PATH_MISSING:'+item.name+':'+prefix)
                if any(v['finite'] is False for v in paths.values()):errors.append('NONFINITE_GRADIENT:'+item.name)
                record.update(status='checked',paths=paths)
        records.append(record)
    return dict(audit_passed=not errors,errors=errors,observations=records,
        effective_training_components=effective,no_parameter_updates=True,
        meaning='component role/path audit only; not authorization, semantic quality or trained compression')

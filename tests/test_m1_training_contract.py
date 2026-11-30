"""Contract/path tests only: no optimizer and no parameter updates."""
from dataclasses import asdict,replace
import copy
import pytest
import torch
from torch import nn
from sglm.m1.training_contract import (PairSupport,GradientObservation,audit_gradient_roles,
    validate_contract,require_training_ready)
from sglm.m1.semantic import ImageBinding
from sglm.m1.losses import configured_paired_js,paired_js
from test_semantic_compression_m1 import fixture,semantics,space,provider_fixture


def contract(mode='unselected'):
    return dict(source_mode=mode,semantic_space=None,source_artifact=None,compression_selection='hard_rules',
        fidelity_role='offline_metric',cell_hw=[4,4],representative_budgets=[256,128],researcher_approved=False,
        pair_js=dict(enabled=False,distribution='pre_dropout',reliable_support_required=True,support_manifest=None),
        losses=[],supervision=None,example_only=False)


def pair_fixture():
    grid,mask,_=fixture();o=semantics(grid,mask);s=semantics(grid,mask)
    ids=torch.arange(16);pairs=torch.stack([ids,ids],-1)[None];reliable=torch.ones(1,16,dtype=torch.bool)
    support=PairSupport.synthetic_fixture(o,s,pairs,reliable,case_id='authored unit fixture, not real matching')
    return o,s,pairs,reliable,support


def test_unselected_contract_is_valid_but_not_trainable_and_fidelity_is_not_failure():
    result=validate_contract(contract())
    assert result['contract_valid'] and not result['semantic_training_ready']
    assert not result['offline_fidelity_requires_gradient']
    assert not any('GRADIENT' in reason for reason in result['missing'])
    assert result['pair_js_status']=='disabled_not_validated'
    with pytest.raises(ValueError,match='prohibited'):require_training_ready(contract())


@pytest.mark.parametrize('mode',['precomputed','frozen_online'])
def test_parameter_free_modes_are_inference_only(mode):
    cfg=contract(mode);cfg['semantic_space']=asdict(space('explicit_classes'))
    cfg['source_artifact']=dict(source_id='unit-evidence',sha256='a'*64,preprocessing_id='unit-native',modalities=['optical'])
    result=validate_contract(cfg)
    assert result['execution_kind']=='inference_and_offline_only' and not result['semantic_training_ready']
    with pytest.raises(ValueError,match='inference/offline'):require_training_ready(cfg)
    cfg['losses']=[dict(name='class_ce',role='training_loss',weight=1)]
    with pytest.raises(ValueError,match='Nontrainable'):validate_contract(cfg)


@pytest.mark.parametrize('case',['mode','fidelity_role','loss_fidelity','class_space','unimplemented_distillation','js_alone','mask_missing'])
def test_invalid_mode_or_supervision_cannot_authorize_training(case):
    cfg=contract('trainable_head')
    if case=='mode':cfg['source_mode']='automatic_teacher'
    if case=='fidelity_role':cfg['fidelity_role']='training_loss'
    if case=='loss_fidelity':cfg['losses']=[dict(name='representative_fidelity',role='training_loss',weight=1)]
    if case=='class_space':
        cfg['semantic_space']=asdict(space('latent_topics'));cfg['losses']=[dict(name='class_ce',role='training_loss',weight=1)]
    if case=='unimplemented_distillation':cfg['losses']=[dict(name='teacher_KL',role='training_loss',weight=1)]
    if case=='js_alone':
        cfg['semantic_space']=asdict(space('latent_topics'));cfg['pair_js']['enabled']=True
        cfg['losses']=[dict(name='paired_js',role='training_loss',weight=1)]
    if case=='mask_missing':
        cfg['semantic_space']=asdict(space('explicit_classes'));cfg['losses']=[dict(name='class_ce',role='training_loss',weight=1)]
    with pytest.raises(ValueError):require_training_ready(cfg)


def test_explicit_test_recipe_readiness_is_not_an_operational_trainer():
    cfg=contract('trainable_head');cfg['semantic_space']=asdict(space('explicit_classes'))
    cfg['losses']=[dict(name='class_ce',role='training_loss',weight=1)]
    cfg['supervision']=dict(source_id='unit-test labels only',artifact_sha256='a'*64,mask_rule='explicit unit-test labels, ignore255',modalities=['optical','sar'])
    cfg['researcher_approved']=True
    result=validate_contract(cfg)
    assert result['semantic_training_ready'] and result['production_training_allowed'] is False
    cfg['example_only']=True
    with pytest.raises(ValueError,match='EXAMPLE'):require_training_ready(cfg)


def test_default_js_disabled_is_explicit_unvalidated_and_needs_no_fabricated_pairs():
    o,s,pairs,mask,support=pair_fixture()
    result=configured_paired_js(o,s)
    assert result.count==0 and result.value==0 and result.statistics['status']=='disabled_not_validated'
    with pytest.raises(ValueError,match='Disabled'):configured_paired_js(o,s,pairs=pairs)
    with pytest.raises(ValueError,match='evidence'):configured_paired_js(o,s,enabled=True,pairs=pairs,pair_supervision_mask=mask)


def test_raw_active_js_requires_evidence_even_for_equal_coordinates_or_all_one_masks():
    o,s,pairs,mask,support=pair_fixture()
    with pytest.raises(ValueError,match='provenance'):paired_js(o,s,pairs,mask)
    for kind in ['same_coordinates','same_cell_number','same_group_number','synthetic_geometry_only']:
        with pytest.raises(ValueError,match='reliable evidence'):
            replace(support,source_kind=kind).validate(o,s,pairs,mask)


@pytest.mark.parametrize('change',['mask_dtype','mask_shape','mask_modified','pairs_modified','source_empty','channels','invalid_region'])
def test_illegal_pair_mask_or_stale_evidence_raises(change):
    o,s,pairs,mask,support=pair_fixture()
    if change=='mask_dtype':mask=mask.float()
    if change=='mask_shape':mask=mask[:,:1]
    if change=='mask_modified':mask=mask.clone();mask[0,0]=False
    if change=='pairs_modified':pairs=pairs.clone();pairs[0,0,0]=1
    if change=='source_empty':support=replace(support,source_id='')
    if change=='channels':support=replace(support,semantic_space=replace(o.semantic_space_metadata,version='other'))
    if change=='invalid_region':
        v=o.valid_mask.clone();v[0,0]=False;prob=o.probabilities.clone();prob[0,0]=0
        o=replace(o,valid_mask=v,available_mask=v,probabilities=prob)
    with pytest.raises(ValueError):paired_js(o,s,pairs,mask,support=support)


def test_real_support_needs_both_image_identities_and_no_synthetic_claim():
    o,s,pairs,mask,support=pair_fixture()
    with pytest.raises(ValueError,match='bindings'):
        replace(support,source_kind='audited_correspondences',test_only=False).validate(o,s,pairs,mask)
    o=replace(o,semantic_space_metadata=space('explicit_classes'),image_binding=ImageBinding(('pair',),'optical','frame-v1'))
    s=replace(s,semantic_space_metadata=space('explicit_classes'),image_binding=ImageBinding(('pair',),'sar','frame-v1'))
    real=PairSupport.declare(o,s,pairs,mask,source_kind='audited_correspondences',source_id='unit-artifact-not-project-data',
        source_version='v1',evidence_sha256='a'*64,channel_alignment_evidence='unit explicit labels order',
        coordinate_transform='unit enumerated original-grid member mapping',valid_region_rule='unit both valid',mask_generation_rule='authored unit mask')
    result=paired_js(o,s,pairs,mask,support=real)
    assert result.count==16 and result.statistics['support']['coordinate_transform']==real.coordinate_transform
    other=replace(s,image_binding=replace(s.image_binding,sample_ids=('other',)))
    with pytest.raises(ValueError,match='identity'):paired_js(o,other,pairs,mask,support=real)


class Model(nn.Module):
    def __init__(self):
        super().__init__();self.semantic=nn.Linear(2,2);self.matcher=nn.Linear(2,2).requires_grad_(False)


def test_offline_metric_no_gradient_passes_role_audit():
    model=Model();before={n:p.detach().clone() for n,p in model.named_parameters()}
    result=audit_gradient_roles(model,[GradientObservation('representative_fidelity','offline_metric',torch.tensor(.2)),
        GradientObservation('paired_js','disabled',None)])
    assert result['audit_passed'] and result['effective_training_components']==0
    assert result['observations'][0]['status']=='allowed_without_gradient'
    assert all(torch.equal(p,before[n]) for n,p in model.named_parameters())


def test_training_component_must_reach_intended_parameters_without_protected_updates():
    model=Model();value=model.semantic(torch.ones(1,2)).square().sum()
    result=audit_gradient_roles(model,[GradientObservation('class_ce','training_loss',value,('semantic.',),1)])
    assert result['audit_passed'] and result['effective_training_components']==1
    assert all(p.grad is None for p in model.parameters())  # autograd.grad does not accumulate/update
    bad=audit_gradient_roles(model,[GradientObservation('class_ce','training_loss',torch.tensor(.2),('semantic.',),1)])
    assert not bad['audit_passed']
    disconnected=torch.tensor(.2,requires_grad=True)
    bad=audit_gradient_roles(model,[GradientObservation('class_ce','training_loss',disconnected,('semantic.',),1)])
    assert not bad['audit_passed']
    model.matcher.requires_grad_(True)
    bad=audit_gradient_roles(model,[GradientObservation('class_ce','training_loss',value,('semantic.',),1)])
    assert not bad['audit_passed'] and any('PROTECTED' in e for e in bad['errors'])


def test_empty_training_evidence_is_skipped_not_reported_as_training():
    result=audit_gradient_roles(Model(),[GradientObservation('class_ce','training_loss',torch.tensor(0.),('semantic.',),0)])
    assert result['audit_passed'] and result['effective_training_components']==0
    assert result['observations'][0]['status']=='skipped_empty_supervision'
    with pytest.raises(ValueError):audit_gradient_roles(Model(),[GradientObservation('representative_fidelity','training_loss',torch.tensor(.2))])

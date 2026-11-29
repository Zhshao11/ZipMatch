from dataclasses import replace
import math
from unittest.mock import patch
import pytest
import torch
from torch import nn
from sglm.identity import Coordinates,OriginalFeatureReference,IdentityMatcher,RepresentativeAssociations
from sglm.representation_matching import (SupportLayout,Representation,IdentityBuilder,
    RepresentationMatcher,IdentityLocalizer,correlate_representations,associate_representatives)
from sglm.identity_supervision import identity_interface_loss,require_native_identity
from sglm.t02.data import load_t02_config
from sglm.t02.loss import b0_loss


def reference(b=2,n=6):
    mask=torch.ones(b,16,24,dtype=torch.bool)
    return OriginalFeatureReference(torch.randn(b,n,2,requires_grad=True),torch.randn(b,16,8,12,requires_grad=True),
        Coordinates.native((16,24),(2,3),mask),Coordinates.native((16,24),(8,12),mask))


def arbitrary(features,anchors=None,ref=None):
    b,r,_=features.shape;ref=reference(b) if ref is None else ref
    indices=torch.arange(r).expand(b,-1)
    support=SupportLayout.checked(indices,torch.arange(r+1).expand(b,-1),ref.descriptors.shape[1])
    anchors=torch.randn(b,r,2)*7+.123 if anchors is None else anchors
    return Representation(features,anchors,torch.ones(b,r,dtype=torch.bool),support,ref)


@pytest.mark.parametrize('mode',['normal','strict'])
def test_actual_representative_features_shapes_and_ids(mode):
    q=torch.tensor([[[1.,0.],[0.,1.]]],requires_grad=True)
    k=torch.tensor([[[0.,1.],[1.,0.],[-1.,0.]]],requires_grad=True)
    optical=arbitrary(q,torch.tensor([[[.2,8.7],[13.125,4.75]]]))
    sar=arbitrary(k,torch.tensor([[[17.3,2.9],[1.25,7.625],[3.3,9.9]]]))
    result=correlate_representations(optical,sar,torch.tensor(math.log(.1)),torch.tensor(0.),mode)
    assert result['coarse_correlation'].shape==(1,2,3)
    assert result['row_logits'].shape==(1,2,4) and result['reverse_logits'].shape==(1,3,3)
    expected=torch.tensor([[[0.,1.,-1.],[1.,0.,0.]]])
    assert torch.equal(result['coarse_correlation'],expected)
    a=associate_representatives(result,0,.01,True)
    assert a.source_ids.tolist()==[0,1] and a.target_ids.tolist()==[1,0]
    assert a.valid_mask.tolist()==[True,True] and a.association_ids.tolist()==[0,1]
    # Poison the original cache; the association MUST still use representative tensors.
    with torch.no_grad():optical.original_feature_reference.descriptors.fill_(999)
    again=correlate_representations(optical,sar,torch.tensor(math.log(.1)),torch.tensor(0.),mode)
    assert torch.equal(result['coarse_correlation'],again['coarse_correlation'])
    altered=replace(optical,representative_features=q.flip(1))
    new=correlate_representations(altered,sar,torch.tensor(math.log(.1)),torch.tensor(0.),mode)
    assert associate_representatives(new,0,.01).target_ids.tolist()==[0,1]
    loss=(result['coarse_correlation']*torch.arange(6).reshape(1,2,3)).sum();loss.backward()
    assert q.grad is not None and k.grad is not None and torch.isfinite(q.grad).all()
    assert optical.original_feature_reference.descriptors.grad is None


def test_fixed_budget_batch_variable_member_lengths_and_padding():
    ref=reference();features=torch.randn(2,2,2)
    idx=torch.tensor([[0,1,2,3,-1],[0,1,2,3,4]])
    off=torch.tensor([[0,2,4],[0,1,5]])
    p=Representation(features,torch.randn(2,2,2),torch.ones(2,2,dtype=torch.bool),SupportLayout.checked(idx,off,6),ref)
    p.validate(strict=True)
    assert p.budget==2 and p.support_offsets[:,-1].tolist()==[4,5]
    # Empty budget slots keep stable IDs and must be masked, not removed.
    off=torch.tensor([[0,4,4],[0,5,5]])
    masked=replace(p,support=SupportLayout.checked(idx,off,6),representative_valid_mask=torch.tensor([[True,False],[True,False]]))
    masked.validate(strict=True)
    with pytest.raises(ValueError,match='empty support'):
        replace(masked,representative_valid_mask=torch.ones(2,2,dtype=torch.bool)).validate(strict=True)
    with pytest.raises(NotImplementedError,match='multi-member'):p.require_identity()


@pytest.mark.parametrize('kind',['global_batch_id','tail_padding','bad_offset','float_index','inference_tensor'])
def test_csr_construction_rejects_illegal_inputs(kind):
    idx=torch.tensor([[0,1,-1],[2,3,4]]);off=torch.tensor([[0,1,2],[0,2,3]])
    if kind=='global_batch_id':idx[0,0]=6
    if kind=='tail_padding':idx[0,2]=1
    if kind=='bad_offset':off[0,-1]=4
    if kind=='float_index':idx=idx.float()
    if kind=='inference_tensor':
        with torch.inference_mode():idx=idx.clone();off=off.clone()
    with pytest.raises(ValueError):SupportLayout.checked(idx,off,6)


def test_mutated_csr_invalidates_certificate_in_normal_mode():
    p=arbitrary(torch.randn(1,2,2));p.support.indices[0,0]=5
    with pytest.raises(ValueError,match='mutated'):p.validate()


def test_hot_path_no_full_csr_checks_or_python_tensor_reads():
    ref=reference();mask=torch.ones(2,2,3,dtype=torch.bool);builder=IdentityBuilder()
    with torch.inference_mode():p=builder(ref,mask);q=builder(ref,mask)
    assert p.support is q.support and p.representative_features is ref.descriptors
    assert p.representative_anchors.data_ptr()==q.representative_anchors.data_ptr()
    with patch.object(SupportLayout,'validate',side_effect=AssertionError('full CSR scan')), \
         patch.object(torch.Tensor,'__bool__',side_effect=AssertionError('tensor host read')), \
         patch('torch.equal',side_effect=AssertionError('content equality')):
        correlate_representations(p,q,torch.tensor(-2.),torch.tensor(0.),'normal')
        p.require_identity()
    with patch.object(SupportLayout,'validate',side_effect=AssertionError('strict scan')):
        with pytest.raises(AssertionError,match='strict scan'):
            correlate_representations(p,q,torch.tensor(-2.),torch.tensor(0.),'strict')


def test_dynamic_dustbins_invalid_rows_and_rejection():
    p=arbitrary(torch.tensor([[[1.,0.],[0.,1.]]]))
    q=arbitrary(torch.tensor([[[1.,0.],[0.,1.],[-1.,0.]]]))
    q=replace(q,representative_valid_mask=torch.zeros(1,3,dtype=torch.bool))
    out=correlate_representations(p,q,torch.tensor(-2.),torch.tensor(0.))
    assert (out['row_logits'].argmax(-1)==3).all()  # target dustbin is Rs, not 1024
    assert len(associate_representatives(out,0,.01).source_ids)==0
    q=replace(q,representative_valid_mask=torch.ones(1,3,dtype=torch.bool))
    p=replace(p,representative_valid_mask=torch.zeros(1,2,dtype=torch.bool))
    out=correlate_representations(p,q,torch.tensor(-2.),torch.tensor(0.))
    assert (out['reverse_logits'].argmax(-1)==2).all()
    assert len(associate_representatives(out,0,.01).source_ids)==0
    with pytest.raises(ValueError):associate_representatives(out,1,.01)


@pytest.mark.parametrize('mode',['normal','strict'])
def test_full_matcher_zero_difference_against_frozen(mode):
    torch.manual_seed(20261125);cfg=load_t02_config()
    old=IdentityMatcher(cfg).eval();new=RepresentationMatcher(cfg,check_mode=mode).eval()
    new.load_state_dict(old.state_dict(),strict=True)
    assert sum(p.numel() for p in new.parameters())==37219
    args=[torch.rand(2,3,256,256),torch.rand(2,1,256,256),torch.ones(2,256,256,dtype=torch.bool),torch.ones(2,256,256,dtype=torch.bool)]
    args[3][0,:,:32]=False
    with torch.inference_mode():
        old_results=old.predict(*args);new_results=new.predict(*args)
        for a,b in zip(old_results,new_results):
            for key in ['source','target','score','coarse_target','source_representative_ids','target_representative_ids','association_ids']:
                assert torch.equal(a[key],b[key]),key
        args[2].zero_();args[3].zero_()
        assert all(len(p['source'])==0 for p in new.predict(*args))


@pytest.mark.parametrize('step',[0,400])
def test_identity_bridge_loss_and_gradients_equal_legacy(step):
    torch.manual_seed(8);cfg=load_t02_config();old=IdentityMatcher(cfg).train();new=RepresentationMatcher(cfg).train()
    new.load_state_dict(old.state_dict())
    batch=dict(optical=torch.rand(1,3,256,256),sar_aug=torch.rand(1,1,256,256),optical_valid_mask=torch.ones(1,256,256,dtype=torch.bool),sar_aug_valid_mask=torch.ones(1,256,256,dtype=torch.bool),A_forward=torch.eye(2,3)[None])
    args=[batch[k] for k in ['optical','sar_aug','optical_valid_mask','sar_aug_valid_mask']]
    output=old(*args);loss,details=b0_loss(old,output,batch,cfg,step);loss.backward()
    output=new(*args);new_loss,new_details=identity_interface_loss(new,output,batch,cfg,step);new_loss.backward()
    assert torch.equal(loss,new_loss) and details==new_details
    for (name,a),(other,b) in zip(old.named_parameters(),new.named_parameters()):
        assert name==other
        assert (a.grad is None and b.grad is None) or torch.equal(a.grad,b.grad),name


def test_training_uses_replaceable_localize_adapter():
    class ShiftAdapter(nn.Module):
        def __init__(self):
            super().__init__();self.shift=nn.Parameter(torch.tensor([.3,-.2]));self.calls=0
        def forward(self,head,a,optical,sar,check_mode):
            self.calls+=1
            result=IdentityLocalizer()(head,a,optical,sar,check_mode)
            result.target_points=result.target_points+self.shift
            return result
    torch.manual_seed(8);cfg=load_t02_config();model=RepresentationMatcher(cfg).train();model.localization_adapter=ShiftAdapter()
    mask=torch.ones(1,256,256,dtype=torch.bool)
    batch=dict(optical=torch.rand(1,3,256,256),sar_aug=torch.rand(1,1,256,256),optical_valid_mask=mask,sar_aug_valid_mask=mask,A_forward=torch.eye(2,3)[None])
    output=model(batch['optical'],batch['sar_aug'],mask,mask)
    loss,_=identity_interface_loss(model,output,batch,cfg,0);loss.backward()
    assert model.localization_adapter.calls==1
    assert model.localization_adapter.shift.grad is not None and model.localization_adapter.shift.grad.abs().sum()>0
    # A non-identity layout must fail before fixed-grid labels/CE are evaluated.
    q=arbitrary(torch.rand(1,2,2))
    with pytest.raises(NotImplementedError):require_native_identity(dict(representations=(q,q)))


def test_model_does_not_call_legacy_correlation_or_coordinate_id_inverse():
    cfg=load_t02_config();model=RepresentationMatcher(cfg).eval()
    args=[torch.rand(1,3,256,256),torch.rand(1,1,256,256),torch.ones(1,256,256,dtype=torch.bool),torch.ones(1,256,256,dtype=torch.bool)]
    with patch.object(model,'correlate',side_effect=AssertionError('legacy correlate')), \
         patch('sglm.t05.UniformB0.coarse_matches',side_effect=AssertionError('legacy coordinates')):
        with torch.no_grad():model.predict(*args)
    model.representative_budgets=(256,128)
    with pytest.raises(ValueError,match='fixed representative budgets'):model(*args)


def test_forward_uses_per_side_representations_with_different_budgets():
    # Test doubles only: no production compression builder is supplied.
    class FixtureBuilder:
        def __init__(self,r):self.r=r
        def __call__(self,ref,mask):
            b,_,d=ref.descriptors.shape
            descriptors=torch.ones(b,self.r,d,device=ref.descriptors.device)
            ids=torch.arange(self.r,device=descriptors.device).expand(b,-1)
            offsets=torch.arange(self.r+1,device=descriptors.device).expand(b,-1)
            return Representation(descriptors,torch.full((b,self.r,2),3.25,device=descriptors.device),
                torch.ones(b,self.r,dtype=torch.bool,device=descriptors.device),SupportLayout.checked(ids,offsets,1024),ref)
    cfg=load_t02_config();model=RepresentationMatcher(cfg,representation_builder=FixtureBuilder(2),
        sar_representation_builder=FixtureBuilder(3),representative_budgets=(2,3)).eval()
    mask=torch.ones(1,256,256,dtype=torch.bool)
    with torch.no_grad():out=model(torch.rand(1,3,256,256),torch.rand(1,1,256,256),mask,mask)
    assert out['coarse_correlation'].shape==(1,2,3)
    assert torch.equal(out['coarse_correlation'],torch.full((1,2,3),32.))
    with pytest.raises(NotImplementedError):model.localize(out,model.associate(out,0))


def test_localizer_validates_bounds_and_rejects_general_support():
    ref=reference(b=1);rep=IdentityBuilder()(ref,torch.ones(1,2,3,dtype=torch.bool))
    ids=torch.tensor([6]);a=RepresentativeAssociations(0,ids,ids,torch.ones(1),torch.ones(1,dtype=torch.bool),torch.tensor([0]))
    with pytest.raises(ValueError,match='ID out of range'):
        IdentityLocalizer()(None,a,rep,rep,'strict')
    with pytest.raises(NotImplementedError):
        IdentityLocalizer()(None,a,arbitrary(torch.rand(1,2,2)),rep)

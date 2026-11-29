from dataclasses import replace
import inspect
import numpy as np
import pytest
import torch
from sglm.identity import (Coordinates,OriginalFeatureReference,IdentityBuilder,IdentityMatcher,
    RepresentativeAssociations,localize_identity)
from sglm.t02.model import B0Full,LocalCorrelation
from sglm.t02.data import load_t02_config
from sglm.t02.loss import b0_loss
from sglm.evaluation import estimate_from_correspondences,evaluate_transform,summarize_evaluations


def representation(b=2,h=3,w=5):
    d=torch.arange(b*h*w*32,dtype=torch.float32).reshape(b,h*w,32).requires_grad_()
    fine=torch.randn(b,16,h*4,w*4,requires_grad=True)
    mask=torch.ones(b,h*8,w*8,dtype=torch.bool)
    ref=OriginalFeatureReference(d,fine,Coordinates.native((h*8,w*8),(h,w),mask),
        Coordinates.native((h*8,w*8),(h*4,w*4),mask))
    valid=torch.ones(b,h,w,dtype=torch.bool);valid[0,0,0]=False
    return IdentityBuilder()(ref,valid)


def test_identity_alias_members_batch_and_invalid_slots():
    p=representation();p.require_identity()
    assert p.representative_features is p.original_feature_reference.descriptors
    assert p.representative_features.data_ptr()==p.original_feature_reference.descriptors.data_ptr()
    assert p.original_feature_reference.fine_features.requires_grad
    for b in range(2):
        for n in range(15):
            start,end=p.support_offsets[b,n:n+2]
            assert p.support_indices[b,start:end].tolist()==[n]
            assert torch.equal(p.representative_features[b,n],p.original_feature_reference.descriptors[b,n])
            assert p.representative_anchors[b,n].tolist()==[8*(n%5)+3.5,8*(n//5)+3.5]
    assert not p.representative_valid_mask[0,0] and p.representative_valid_mask[1,0]
    p.representative_features.sum().backward()
    assert torch.equal(p.original_feature_reference.descriptors.grad,torch.ones_like(p.representative_features))


@pytest.mark.parametrize('kind',['cross_batch','negative','offsets'])
def test_illegal_csr_rejected(kind):
    p=representation();p.support_indices=p.support_indices.clone();p.support_offsets=p.support_offsets.clone()
    if kind=='cross_batch':p.support_indices[0,0]=15  # global batch-1 ID is illegal
    if kind=='negative':p.support_indices[1,2]=-1
    if kind=='offsets':p.support_offsets[1,4]=0
    with pytest.raises(ValueError):p.validate()


@pytest.mark.parametrize('image_hw,feature_hw', [((256,256),(32,32)),((80,152),(10,19)),((59,93),(7,11))])
def test_coordinate_roundtrips_non_square(image_hw,feature_hw):
    c=Coordinates.native(image_hw,feature_hw,torch.ones(1,*image_hw,dtype=torch.bool))
    p=torch.tensor([[0.,0.],[3.25,4.75],[feature_hw[1]-1.,feature_hw[0]-1.]],dtype=torch.float64)
    assert torch.allclose(c.image_to_feature(c.feature_to_image(p)),p,atol=1e-12,rtol=0)
    assert torch.allclose(c.feature_to_image(p[:1]),torch.tensor([[image_hw[1]/feature_hw[1]/2-.5,image_hw[0]/feature_hw[0]/2-.5]],dtype=torch.float64),atol=1e-12,rtol=0)


def test_crop_resize_asymmetric_padding_independent_values():
    # original 100x180; crop at (11,7), 40x80 -> 60x120, pad L3/T5/R9/B7.
    mask=torch.zeros(1,72,132,dtype=torch.bool);mask[:,5:65,3:123]=True
    c=Coordinates((100,180),(72,132),(9,11),(11,7),(40,80),(60,120),(3,5,9,7),mask)
    p=torch.tensor([[11.,7.],[30.,20.],[90.,46.]],dtype=torch.float64)
    expected=torch.tensor([[3.25,5.25],[31.75,24.75],[121.75,63.75]],dtype=torch.float64)
    assert torch.allclose(c.original_to_image(p),expected,atol=1e-12,rtol=0)
    assert torch.equal(c.original_to_image(p.long()),expected.float())
    assert torch.allclose(c.image_to_original(expected),p,atol=1e-12,rtol=0)
    f=c.image_to_feature(expected)
    assert torch.allclose(c.image_to_original(c.feature_to_image(f)),p,atol=1e-12,rtol=0)
    assert torch.equal(c.feature_to_image(torch.tensor([[0,0]])),torch.tensor([[5.5,3.5]]))
    assert torch.allclose(c.image_to_feature(torch.tensor([[6,4]])),torch.tensor([[(6+.5)/12-.5,(4+.5)/8-.5]]),atol=1e-6,rtol=0)
    expected_original=torch.tensor([[(3-3+.5)/1.5-.5+11,(5-5+.5)/1.5-.5+7]])
    assert torch.allclose(c.image_to_original(torch.tensor([[3,5]])),expected_original,atol=1e-6,rtol=0)
    with pytest.raises(ValueError):replace(c,image_hw=(72,133))
    with pytest.raises(ValueError):replace(c,crop_xy=(150,7))


def test_multi_member_support_explicitly_unsupported():
    p=representation(b=1)
    p.support_indices=torch.cat([p.support_indices,torch.tensor([[1]])],1)
    p.support_offsets=p.support_offsets.clone();p.support_offsets[:,1:]+=1
    p.validate()
    with pytest.raises(NotImplementedError,match='multi-member'):p.require_identity()


def test_localization_provenance_masks_empty_and_gradients():
    p=representation();q=representation();head=LocalCorrelation()
    ids=torch.tensor([1,6]);a=RepresentativeAssociations(1,ids,ids,torch.ones(2),torch.tensor([True,False]),torch.tensor([42,73]))
    r=localize_identity(head,a,p,q)
    assert r.association_ids.tolist()==[42,73] and r.valid_mask.tolist()==[True,False]
    assert torch.equal(r.source_points,p.representative_anchors[1,ids])
    r.target_points.sum().backward()
    assert head.project.weight.grad is not None and torch.isfinite(head.project.weight.grad).all()
    assert p.original_feature_reference.fine_features.grad is not None
    a=replace(a,source_ids=ids[:0],target_ids=ids[:0],scores=a.scores[:0],valid_mask=a.valid_mask[:0],association_ids=a.association_ids[:0])
    empty=localize_identity(head,a,p,q)
    assert empty.source_points.shape==(0,2) and empty.valid_mask.shape==(0,)
    with pytest.raises(ValueError,match='batch'):localize_identity(head,replace(a,batch_index=2),p,q)
    with pytest.raises(ValueError,match='mask'):localize_identity(head,replace(a,valid_mask=a.valid_mask.long()),p,q)
    with pytest.raises(ValueError,match='ID'):localize_identity(head,replace(a,source_ids=torch.tensor([15]),target_ids=torch.tensor([0]),scores=torch.ones(1),valid_mask=torch.ones(1,dtype=torch.bool),association_ids=torch.tensor([0])),p,q)


def test_full_model_legacy_equality_reject_invalid_and_gt_free():
    torch.manual_seed(20261125);cfg=load_t02_config()
    old=B0Full(cfg).eval();new=IdentityMatcher(cfg).eval();new.load_state_dict(old.state_dict(),strict=True)
    assert sum(x.numel() for x in new.parameters())==37219
    args=[torch.rand(2,3,256,256),torch.rand(2,1,256,256),torch.ones(2,256,256,dtype=torch.bool),torch.ones(2,256,256,dtype=torch.bool)]
    args[3][0,:,:32]=False
    with torch.no_grad():
        op=old.predict(*args);npred=new.predict(*args);again=new.predict(*args)
        for a,b,c in zip(op,npred,again):
            for key in ['source','target','score','coarse_target']:
                assert torch.equal(a[key],b[key]) and torch.equal(b[key],c[key])  # atol=rtol=0
        args[2].zero_();args[3].zero_()
        for p in new.predict(*args):
            assert len(p['source'])==0 and torch.isfinite(p['target']).all()
        args[2].fill_(True);args[3].fill_(True);new.min_probability=2
        assert all(len(p['source'])==0 for p in new.predict(*args))
    assert 'A_forward' not in inspect.signature(new.predict).parameters
    with pytest.raises(ValueError):new(*[x[:1,:,:128] if x.ndim==4 else x[:1,:128] for x in args])
    with pytest.raises(NotImplementedError):IdentityMatcher(cfg,'semantic')


def test_b0_training_loss_gradient_and_unchanged_math():
    torch.manual_seed(8);cfg=load_t02_config()
    old=B0Full(cfg).train();new=IdentityMatcher(cfg).train();new.load_state_dict(old.state_dict())
    batch=dict(optical=torch.rand(1,3,256,256),sar_aug=torch.rand(1,1,256,256),optical_valid_mask=torch.ones(1,256,256,dtype=torch.bool),sar_aug_valid_mask=torch.ones(1,256,256,dtype=torch.bool),A_forward=torch.eye(2,3)[None])
    args=[batch[k] for k in ['optical','sar_aug','optical_valid_mask','sar_aug_valid_mask']]
    losses=[]
    for m in [old,new]:
        output=m(*args);loss,_=b0_loss(m,output,batch,cfg,0);loss.backward();losses.append(loss.detach())
        assert torch.isfinite(loss)
        for name,p in m.named_parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all(),name
    assert torch.equal(*losses)
    for (na,a),(nb,b) in zip(old.named_parameters(),new.named_parameters()):
        assert na==nb and torch.equal(a.grad,b.grad),na


def test_geometry_failure_denominator_and_strict_thresholds():
    cfg=load_t02_config()['evaluation']
    points=np.array([[1.,1.],[30,1],[1,30],[30,30],[16,2],[2,16]])
    fit=estimate_from_correspondences(points,points+2,np.ones(6),cfg,seed=20261125)
    assert fit['success']
    assert fit==estimate_from_correspondences(points,points+2,np.ones(6),cfg,seed=20261125)
    records=[]
    for source,target,score in [([],[],[]),(points[:2],points[:2],np.ones(2)),(np.zeros((6,2)),np.zeros((6,2)),np.ones(6)),(points,points,np.zeros(6)-1)]:
        f=estimate_from_correspondences(source,target,score,cfg)
        assert not f['success'];records.append(evaluate_transform(f['matrix'],points,points))
    exact=evaluate_transform([[1,0,3],[0,1,0]],points,points)
    assert not exact['success']['3'] and exact['success']['5']  # strict RMSE < threshold
    summary=summarize_evaluations(records+[exact])
    assert summary['image_pairs']==5 and summary['failed_pairs']==4
    assert summary['success_rate@5px']==.2
    f=estimate_from_correspondences(points[:5],points[:5],np.ones(5),cfg)
    assert f['matrix'] is None and f['status']=='ransac_failed_or_insufficient_inliers'

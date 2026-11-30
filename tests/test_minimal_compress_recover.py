from dataclasses import replace
from unittest.mock import patch
import math
import pytest
import torch
from sglm.identity import Coordinates,OriginalFeatureReference,RepresentativeAssociations
from sglm.representation_matching import correlate_representations
from sglm.m1.minimal_bucket import BucketBuilder,IdentityPackBuilder
from sglm.m1.recovery import RecoveryConfig,recover_members,localize_member_pairs,member_coordinates
from sglm.m1.minimal_pipeline import FrozenRecoveryMatcher
from sglm.m1.semantic import ImageBinding,image_content_hashes
from sglm.t02.model import LocalCorrelation,B0Full
from sglm.t02.data import load_t02_config
from sglm.identity_supervision import require_native_identity


def fixture(h=4,w=4,b=1,d=4,descriptors=None,mask=None):
    descriptors=torch.randn(b,h*w,d) if descriptors is None else descriptors
    mask=torch.ones(b,h,w,dtype=torch.bool) if mask is None else mask
    pixel=mask.repeat_interleave(8,1).repeat_interleave(8,2)
    co=Coordinates.native((h*8,w*8),(h,w),pixel);fi=Coordinates.native((h*8,w*8),(h*4,w*4),pixel)
    ref=OriginalFeatureReference(descriptors,torch.randn(b,16,h*4,w*4),co,fi)
    return ref,mask


def association(source,target,scores=None):
    source=torch.tensor(source,dtype=torch.long);target=torch.tensor(target,dtype=torch.long)
    scores=torch.ones(len(source)) if scores is None else torch.tensor(scores)
    return RepresentativeAssociations(0,source,target,scores,torch.ones(len(source),dtype=torch.bool),torch.arange(len(source)))


def build(h=4,w=4,b=1,d=4,descriptors=None,mask=None,identity=False):
    ref,mask=fixture(h,w,b,d,descriptors,mask)
    return (IdentityPackBuilder() if identity else BucketBuilder()).build(ref,mask,'strict')


def test_bucket_valid_members_exactly_once_partial_empty_and_batch_lengths():
    mask=torch.ones(2,3,5,dtype=torch.bool);mask[0,:2,:2]=False;mask[1,0,0]=False
    pack=build(3,5,2,mask=mask);rep=pack.representation
    assert rep.representative_features.shape==(2,6,4) and pack.members.shape==(2,6,4)
    assert rep.support_offsets[:,-1].tolist()==[11,14]
    assert not rep.representative_valid_mask[0,0] and rep.representative_valid_mask[1,0]
    for b in range(2):
        ids=rep.support_indices[b,:int(rep.support_offsets[b,-1])]
        assert len(ids.unique())==len(ids)
        assert sorted(ids.tolist())==torch.where(mask[b].flatten())[0].tolist()
        assert (rep.support_indices[b,len(ids):]==-1).all()
    assert pack.sizes.max()<=4
    assert pack.sizes[0,-1]==1  # nondivisible bottom-right edge


def test_all_invalid_pack_returns_fixed_empty_slots_finite_and_no_recovery():
    pack=build(mask=torch.zeros(1,4,4,dtype=torch.bool));r=pack.representation
    assert r.budget==4 and not r.representative_valid_mask.any() and r.support_indices.shape==(1,0)
    assert r.representative_features.count_nonzero()==0 and torch.isfinite(r.representative_anchors).all()
    out=recover_members(pack,pack,association([],[]))
    assert not len(out.source_ids) and out.diagnostics['actual_local_correlation_elements']==0


def test_identity_preserves_original_descriptor_alias_and_masks():
    pack=build(identity=True);ref=pack.representation.original_feature_reference
    assert pack.representation.representative_features is ref.descriptors
    assert torch.equal(pack.representation.representative_features,ref.descriptors)
    assert pack.members[0,:,0].tolist()==list(range(16))


def test_bucket_aggregates_original_values_and_fallback_not_metric_copies():
    d=torch.tensor([[[2.,0.],[-2.,0.],[0.,0.],[0.,0.]]]);before=d.clone()
    pack=build(1,4,d=2,descriptors=d)
    assert torch.equal(d,before)
    assert torch.equal(pack.representation.representative_features,torch.tensor([[[1.,0.],[0.,0.]]]))
    assert pack.zero_mean_fallbacks==1 and pack.all_zero_groups==1
    d=torch.tensor([[[2.,0.],[0.,1.]]]);pack=build(1,2,d=2,descriptors=d)
    assert torch.allclose(pack.representation.representative_features,torch.tensor([[[2/math.sqrt(5),1/math.sqrt(5)]]]),atol=1e-7,rtol=0)


def test_two_different_grids_counts_and_xy_metadata_roundtrip():
    o=build(3,5);s=build(4,6)
    out=correlate_representations(o.representation,s.representation,torch.tensor(-2.),torch.tensor(0.))
    assert out['coarse_correlation'].shape==(1,6,6)
    s=build(2,7);out=correlate_representations(o.representation,s.representation,torch.tensor(-2.),torch.tensor(0.))
    assert out['coarse_correlation'].shape==(1,6,4)
    ids=torch.tensor([0,4,14]);coords=member_coordinates(o.representation.original_feature_reference,ids)
    assert coords.tolist()==[[3.5,3.5],[35.5,3.5],[35.5,19.5]]
    co=o.representation.original_feature_reference.coarse_coordinates
    assert torch.equal(co.image_to_feature(coords),torch.tensor([[0.,0.],[4.,0.],[4.,2.]]))


def test_representative_changes_coarse_matrix_only_member_changes_recovery_fixed_candidates():
    d=torch.eye(4)[None];o=build(2,2,descriptors=d);s=build(2,2,descriptors=d.clone())
    a=association([0],[0],[.9]);r=recover_members(o,s,a)
    assert r.source_ids.tolist()==[0,1,2,3] and r.target_ids.tolist()==[0,1,2,3]
    # k_rep=1 means one domain PER source representative, not one member pair.
    assert r.diagnostics['actual_local_correlation_elements']==16
    s.representation.original_feature_reference.descriptors[0]=d[0].flip(0)
    changed=recover_members(o,s,a)
    assert changed.target_ids.tolist()==[3,2,1,0]
    coarse=correlate_representations(o.representation,s.representation,torch.tensor(-2.),torch.tensor(0.))
    altered=replace(o.representation,representative_features=-o.representation.representative_features)
    other=correlate_representations(altered,s.representation,torch.tensor(-2.),torch.tensor(0.))
    assert not torch.equal(coarse['coarse_correlation'],other['coarse_correlation'])


def test_member_coordinate_not_representative_anchor_and_bad_support_cannot_global_research():
    d=torch.eye(4)[None];o=build(1,4,descriptors=d);s=build(1,4,descriptors=d.clone())
    # Domain0 source only contains members0/1; domain1 target only2/3.
    wrong=recover_members(o,s,association([0],[1]))
    assert set(wrong.source_ids.tolist())<={0,1} and set(wrong.target_ids.tolist())<={2,3}
    correct=recover_members(o,s,association([0],[0]))
    assert correct.source_ids.tolist()==[0,1]
    ref=o.representation.original_feature_reference
    assert not torch.equal(member_coordinates(ref,correct.source_ids),o.representation.representative_anchors[0,:1].expand(2,-1))
    # Anchor tampering cannot change recovered IDs or common refinement locations.
    o.representation=replace(o.representation,representative_anchors=torch.full_like(o.representation.representative_anchors,99.))
    head=LocalCorrelation().eval();localized=localize_member_pairs(head,o,s,correct)
    assert torch.equal(localized['source'],member_coordinates(ref,correct.source_ids))
    assert ((localized['target']-localized['coarse_target']).abs()<=6.000001).all()


def test_member_ties_choose_lowest_original_ids_repeatable_and_zero_norm_rejects():
    d=torch.ones(1,4,4);o=build(2,2,descriptors=d);a=association([0],[0])
    first=recover_members(o,o,a);second=recover_members(o,o,a)
    assert first.source_ids.tolist()==[0] and first.target_ids.tolist()==[0]
    assert torch.equal(first.source_ids,second.source_ids)
    zero=build(2,2,descriptors=torch.zeros_like(d));r=recover_members(zero,zero,a)
    assert len(r.source_ids)==0 and r.diagnostics['negative_or_zero_norm_rejected']>0


def test_budgets_admit_whole_domains_and_sort_priorities_no_partial_matrix():
    o=build(4,4);a=association([0,1,2],[0,1,2],[.1,.9,.8])
    r=recover_members(o,o,a,RecoveryConfig(e_max=2,c_max=16,p_max=1,f_max=1))
    assert r.diagnostics['actual_local_correlation_elements']==16
    assert r.diagnostics['admitted_member_comparisons']==16
    assert r.diagnostics['c_max_truncated']==2 and r.representative_source_ids.unique().tolist()==[1]
    r=recover_members(o,o,a,RecoveryConfig(e_max=1,c_max=100,p_max=100,f_max=100))
    assert r.diagnostics['e_max_truncated']==2
    assert r.representative_source_ids.unique().tolist()==[1]
    d=torch.eye(4)[None];o=build(2,2,descriptors=d)
    r=recover_members(o,o,association([0],[0]),RecoveryConfig(p_max=3,f_max=2))
    assert r.diagnostics['p_max_truncated']==1 and r.diagnostics['f_max_truncated']==1 and len(r.source_ids)==2


def test_duplicate_domains_k_one_conflicts_and_bad_ids():
    pack=build(4,4);a=association([0,0,1],[0,1,0],[.9,.5,.7])
    r=recover_members(pack,pack,a)
    assert r.diagnostics['k_rep_truncated']==1
    assert len(r.source_ids.unique())==len(r.source_ids) and len(r.target_ids.unique())==len(r.target_ids)
    with pytest.raises(ValueError,match='ID out of range'):recover_members(pack,pack,association([4],[0]))
    with pytest.raises(NotImplementedError):RecoveryConfig(k_rep=2)
    with pytest.raises(ValueError):RecoveryConfig(c_max=-1)


def test_recovery_bmm_only_bounded_local_shapes():
    d=torch.randn(1,16,4);pack=build(descriptors=d);shapes=[];original=torch.bmm
    def capture(a,b):shapes.append((a.shape,b.shape));return original(a,b)
    with patch('torch.bmm',side_effect=capture):r=recover_members(pack,pack,association([0,1],[0,1]))
    assert sum(a[0]*a[1]*b[2] for a,b in shapes)==r.diagnostics['actual_local_correlation_elements']==32
    assert all(a[1]<=4 and b[2]<=4 for a,b in shapes)


def test_inference_entry_binding_frozen_state_old_guards_and_identity_localizer_equality():
    torch.manual_seed(12);cfg=load_t02_config();model=FrozenRecoveryMatcher(cfg,'A1');old=B0Full(cfg).eval();old.load_state_dict(model.matcher.state_dict())
    optical=torch.rand(1,3,256,256);sar=torch.rand(1,1,256,256);valid=torch.ones(1,256,256,dtype=torch.bool)
    bindings=(ImageBinding(('x',),'optical','native',image_content_hashes(optical)),ImageBinding(('x',),'sar','native',image_content_hashes(sar)))
    with torch.inference_mode():out=model(optical,sar,valid,valid,image_bindings=bindings,trace=True);reference=old.predict(optical,sar,valid,valid)[0]
    assert torch.equal(out['source'],reference['source']) and torch.equal(out['target'],reference['target'])
    assert torch.equal(out['representative_scores'],reference['score'])
    assert all(not p.requires_grad and p.grad is None for p in model.parameters())
    with pytest.raises(RuntimeError,match='inference only'):model.train()
    with pytest.raises(NotImplementedError):model.matching_loss()
    with pytest.raises(ValueError,match='hash'):model(optical+1,sar,valid,valid,image_bindings=bindings)
    bucket=FrozenRecoveryMatcher(cfg,'B');bucket.load_frozen_state(old.state_dict())
    shapes=[];original_bmm=torch.bmm
    def capture(a,b):shapes.append((a.shape,b.shape));return original_bmm(a,b)
    before={k:v.clone() for k,v in bucket.state_dict().items()}
    with torch.inference_mode(),patch('torch.bmm',side_effect=capture):bo=bucket(optical,sar,valid,valid,image_bindings=bindings,trace=True)
    assert not any(a[1]==1024 and b[2]==1024 for a,b in shapes)
    assert any(a[1]==256 and b[2]==256 for a,b in shapes)
    assert all(torch.equal(v,bucket.state_dict()[k]) for k,v in before.items())
    assert bo['counts']['representative_correlation_shape']==[1,256,256]
    bucket.check_mode='strict'
    strict=bucket(optical,sar,valid,valid,image_bindings=bindings)
    assert bo['counts']==strict['counts']
    for key in ['source','target','score','source_member_ids','target_member_ids','candidate_domains_source','candidate_domains_target']:
        assert torch.equal(bo[key],strict[key])
    output={'representations':tuple(p.representation for p in bo['packs'])}
    with pytest.raises(NotImplementedError):require_native_identity(output)
    # Old identity-only localizer is still guarded; new public inference is opt-in.
    with pytest.raises(NotImplementedError):bucket.matcher.localize(output,bo['associations'])



def test_crop_resize_padding_nonsquare_member_to_original_coordinates():
    mask=torch.ones(1,40,64,dtype=torch.bool)
    c=Coordinates((100,200),(40,64),(5,8),(20,10),(40,60),(32,48),(8,4,8,4),mask)
    original=torch.tensor([[20.,10.],[79.,49.],[50.25,25.75]])
    image=c.original_to_image(original)
    assert torch.allclose(c.image_to_original(image),original,atol=1e-5,rtol=0)
    assert torch.allclose(c.feature_to_image(c.image_to_feature(image)),image,atol=1e-5,rtol=0)
    ref=OriginalFeatureReference(torch.randn(1,40,4),torch.randn(1,16,20,32),c,
        replace(c,feature_hw=(20,32)))
    ids=torch.tensor([0,7,39]);xy=member_coordinates(ref,ids)
    expected=torch.tensor([[3.5,3.5],[59.5,3.5],[59.5,35.5]])
    assert torch.equal(xy,expected)
    assert torch.allclose(c.original_to_image(c.image_to_original(xy)),xy,atol=1e-5,rtol=0)


def test_malformed_pack_capacity_lengths_and_csr_rejected():
    p=build()
    with pytest.raises(ValueError,match='capacity'):replace(p,members=p.members[:,:,:3],member_valid=p.member_valid[:,:,:3]).validate('strict')
    with pytest.raises(ValueError,match='lengths mismatch'):replace(p,sizes=p.sizes-1).validate('strict')
    # Duplicate cache member cannot silently replace its CSR member.
    m=p.members.clone();m[0,0,1]=m[0,0,0]
    with pytest.raises(ValueError,match='CSR/member cache'):replace(p,members=m).validate('strict')


def test_full_empty_input_normal_strict_equal_and_geometry_failure_retained():
    from sglm.evaluation import estimate_from_correspondences,evaluate_transform,summarize_evaluations
    cfg=load_t02_config();model=FrozenRecoveryMatcher(cfg,'B')
    o=torch.zeros(1,3,256,256);s=torch.zeros(1,1,256,256);mask=torch.zeros(1,256,256,dtype=torch.bool)
    bindings=(ImageBinding(('empty',),'optical','native',image_content_hashes(o)),ImageBinding(('empty',),'sar','native',image_content_hashes(s)))
    out=model(o,s,mask,mask,image_bindings=bindings)
    model.check_mode='strict';strict=model(o,s,mask,mask,image_bindings=bindings)
    assert out['counts']==strict['counts']
    for key in ['source','target','score','source_member_ids','target_member_ids']:
        assert torch.equal(out[key],strict[key]) and not len(out[key])
    assert out['counts']['representative_slots']==[256,256] and out['counts']['valid_representatives']==[0,0]
    fit=estimate_from_correspondences(out['source'].numpy(),out['target'].numpy(),out['score'].numpy(),cfg['evaluation'],seed=cfg['seed'])
    assert fit['matrix'] is None and fit['status']!='ok'
    ev=evaluate_transform(fit['matrix'],torch.zeros(4,2).numpy(),torch.zeros(4,2).numpy(),cfg['evaluation']['success_thresholds_px'],status=fit['status'])
    total=summarize_evaluations([ev]);assert total['image_pairs']==1 and total['solved_pairs']==0



def test_bucket_repeated_device_outputs_bitwise_deterministic():
    device='cuda' if torch.cuda.is_available() else 'cpu'
    torch.manual_seed(914)
    ref,mask=fixture(32,32,2,64)
    mask[0,0,:5]=False;mask[1,2:5,1]=False
    ref.descriptors=ref.descriptors.to(device);ref.fine_features=ref.fine_features.to(device)
    ref.coarse_coordinates=replace(ref.coarse_coordinates,valid_pixel_mask=ref.coarse_coordinates.valid_pixel_mask.to(device))
    ref.fine_coordinates=replace(ref.fine_coordinates,valid_pixel_mask=ref.fine_coordinates.valid_pixel_mask.to(device))
    mask=mask.to(device);builder=BucketBuilder()
    first=builder.build(ref,mask,'normal')
    for _ in range(20):
        other=builder.build(ref,mask,'normal')
        for key in ['representative_features','representative_anchors','representative_valid_mask','support_indices','support_offsets']:
            assert torch.equal(getattr(first.representation,key),getattr(other.representation,key))

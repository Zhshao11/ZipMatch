from dataclasses import replace
import copy
import io
import inspect
import math
from unittest.mock import patch
import numpy as np
import pytest
import torch
from sglm.identity import OriginalFeatureReference
from sglm.representation_matching import correlate_representations,associate_representatives,IdentityLocalizer
from sglm.identity_supervision import require_native_identity
from sglm.t02.data import load_t02_config
from sglm.m1.grid import GridMetadata,prepare_validity,align_validity,align_features
from sglm.m1.semantic import (SemanticSpace,SemanticOutput,DualBranchProvider,PrototypeBank,
    PrecomputedProvider,SyntheticProvider,js_divergence,ImageBinding,image_content_hashes)
from sglm.m1.losses import (masked_class_ce,bilateral_class_ce,paired_js,embedding_contrast,
    batch_occupancy_regularizer,embedding_variance_regularizer)
from sglm.m1.compression import CompressionConfig,LocalCompressor
from sglm.m1.pipeline import ModuleOneConfig,ModuleOneMatcher
from sglm.m1.diagnostics import semantic_statistics,spatial_shuffle_within_cells,offline_support_recall
from sglm.m1.training_contract import PairSupport


def fixture_paired_js(optical,sar,pairs,mask):
    """Explicit synthetic test evidence, never a real-data reliability decision."""
    support=PairSupport.synthetic_fixture(optical,sar,pairs,mask,case_id='test_semantic_compression_m1/reliable_pair_fixture') if bool(mask.any()) else None
    return paired_js(optical,sar,pairs,mask,support=support)


def space(mode='synthetic_test',k=2):
    return SemanticSpace(mode,k,'test-only-space','v1','random_untrained' if mode!='synthetic_test' else 'synthetic_fixture',
        class_names=tuple('label'+str(i) for i in range(k)) if mode=='explicit_classes' else (),
        ignore_index=255 if mode=='explicit_classes' else None,
        label_map=tuple((10+i,i) for i in range(k)) if mode=='explicit_classes' else ())


def fixture(h=4,w=4,b=1,d=3,mask=None,features=None):
    grid=GridMetadata.native((h*2,w*2),(h,w))
    mask=torch.ones(b,h,w,dtype=torch.bool) if mask is None else mask
    pixel=mask.repeat_interleave(2,1).repeat_interleave(2,2)
    descriptors=torch.ones(b,h*w,d) if features is None else features
    ref=OriginalFeatureReference(descriptors,torch.ones(b,16,h*2,w*2),grid.coordinates(pixel),
        GridMetadata.native(grid.image_hw,(h*2,w*2)).coordinates(pixel))
    return grid,mask,ref


def semantics(grid,mask,classes=None,spec=None):
    spec=space() if spec is None else spec
    classes=torch.zeros_like(mask,dtype=torch.long) if classes is None else classes
    p=torch.nn.functional.one_hot(classes,spec.k).float().flatten(1,2)
    p=p*mask.flatten(1)[:,:,None]
    return SemanticOutput(p,p,mask.flatten(1),mask.flatten(1),grid,spec).validate()


def groups(rep,b=0):
    return [rep.support_indices[b,int(rep.support_offsets[b,i]):int(rep.support_offsets[b,i+1])].tolist() for i in range(rep.budget)]


def assert_partition(rep,mask,cell_hw):
    h,w=mask.shape[-2:];ch,cw=cell_hw
    for b in range(len(mask)):
        found=[]
        for group in groups(rep,b):
            assert group==sorted(group) and group
            found+=group
            assert len({(i//w//ch,i%w//cw) for i in group})==1
            pending=[group[0]];visited=set(pending)
            while pending:
                i=pending.pop();y,x=divmod(i,w)
                for yy,xx in [(y-1,x),(y+1,x),(y,x-1),(y,x+1)]:
                    j=yy*w+xx
                    if 0<=yy<h and 0<=xx<w and j in group and j not in visited:visited.add(j);pending.append(j)
            assert visited==set(group)
        assert sorted(found)==torch.where(mask[b].flatten())[0].tolist()
        assert len(found)==len(set(found))


def test_validity_dark_sar_and_explicit_nodata_crop_resize_pad():
    image=torch.zeros(1,1,3,5)
    out=prepare_validity(image)
    assert out.valid_mask.all() and out.source=='original_extent_default_valid'
    mask=torch.ones(1,3,5,dtype=torch.bool);mask[:,0,0]=False
    out=prepare_validity(image,mask,crop_xy=(1,1),crop_hw=(2,3),resized_hw=(4,6),padding_ltrb=(1,2,3,1))
    assert out.coverage.shape==(1,7,10) and out.valid_mask[:,2:6,1:7].all()
    assert out.valid_mask.sum()==24
    assert out.grid.crop_xy==(1,1) and out.grid.original_hw==(3,5)
    partial=prepare_validity(torch.zeros(1,1,1,2),torch.tensor([[[True,False]]]),resized_hw=(1,4))
    assert torch.equal(partial.coverage,torch.tensor([[[1.,.75,.25,0.]]]))
    assert partial.valid_mask.tolist()==[[[True,False,False,False]]]
    with pytest.raises(ValueError):prepare_validity(image,mask.float())


def test_nondivisible_area_coverage_and_v2_equivalence():
    mask=torch.tensor([[[True,False,True]]]);g=GridMetadata.native((1,3),(1,2))
    out=align_validity(mask,g,threshold=.7)
    assert torch.allclose(out.coverage,torch.full((1,1,2),2/3),atol=1e-7,rtol=0)
    assert not out.valid_mask.any()
    assert align_validity(mask,g,rule='any').valid_mask.all()
    mask=torch.ones(2,256,256,dtype=torch.bool);mask[0,12,3]=False
    actual=align_validity(mask,GridMetadata.native((256,256),(32,32)))
    expected=torch.nn.functional.avg_pool2d(mask[:,None].float(),8,8)[:,0]>.999
    assert torch.equal(actual.valid_mask,expected)
    with pytest.raises(ValueError):align_validity(mask,GridMetadata.native((255,256),(32,32)))
    with pytest.raises(ValueError):align_validity(mask,GridMetadata.native((256,256),(32,32)),threshold=1)


def test_feature_adapter_spatial_correspondence_and_frames():
    source=GridMetadata.native((6,10),(3,5));target=replace(source,feature_hw=(2,3))
    f=torch.arange(15.).reshape(1,1,3,5)
    result=align_features(f,source,target)
    expected=torch.nn.functional.interpolate(f,size=(2,3),mode='bilinear',align_corners=False)
    assert torch.equal(result,expected)
    wrong=GridMetadata((6,10),(2,3),(8,12),(1,1),(6,10),(6,10),(0,0,0,0))
    with pytest.raises(ValueError,match='frames'):align_features(f,source,wrong)


@pytest.mark.parametrize('kwargs',[dict(mode='implicit'),dict(k=1),dict(space_id=''),dict(class_names=('road','water'))])
def test_semantic_space_rejects_implicit_or_fake_metadata(kwargs):
    with pytest.raises(ValueError):replace(space(),**kwargs)


def test_explicit_space_metadata_requires_names_ignore_mapping():
    explicit=space('explicit_classes',3);assert explicit.k==len(explicit.class_names)
    for kw in [dict(class_names=('x',)),dict(label_map=((10,0),)),dict(ignore_index=10),dict(label_map=((10,0),(10,1),(12,2)))]:
        with pytest.raises(ValueError):replace(explicit,**kw)
    assert not space('latent_topics').class_names


def provider_fixture(mode='synthetic_test'):
    grid=GridMetadata.native((12,18),(3,5));validity=align_validity(torch.ones(1,12,18,dtype=torch.bool),grid)
    p=DualBranchProvider(space(mode),in_channels=4,hidden=8,embedding_dim=4,groups=2)
    return p,torch.randn(1,4,3,5),grid,validity


def test_private_heads_single_bank_independence_and_checkpoint():
    torch.manual_seed(17);p,x,g,v=provider_fixture();p.eval()
    assert not ({id(z) for z in p.heads['optical'].parameters()}&{id(z) for z in p.heads['sar'].parameters()})
    assert not any(isinstance(m,torch.nn.BatchNorm2d) for m in p.modules())
    keys=[k for k in p.state_dict() if 'prototypes' in k];assert keys==['prototype_bank.prototypes']
    params=list(p.parameters());assert len(params)==len({id(z) for z in params})
    before=p.forward_single('optical',x,g,v)
    p.forward_single('sar',x*100,g,v)
    with torch.no_grad():
        for z in p.heads['sar'].parameters():z.add_(10)
    after=p.forward_single('optical',x,g,v)
    assert torch.equal(before.probabilities,after.probabilities)
    assert set(inspect.signature(p.forward_single).parameters)=={'modality','feature','input_grid','validity','binding'}
    buffer=io.BytesIO();torch.save(p.state_dict(),buffer);buffer.seek(0)
    clone,_,_,_=provider_fixture();clone.load_state_dict(torch.load(buffer,weights_only=False));clone.eval()
    assert torch.equal(after.probabilities,clone.forward_single('optical',x,g,v).probabilities)
    bad,_,_,_=provider_fixture('latent_topics')
    with pytest.raises(ValueError,match='space mismatch'):bad.load_state_dict(p.state_dict())


def test_prototype_numerical_rules_invalid_regions_and_dropout():
    with pytest.raises(ValueError):PrototypeBank(2,4,temperature=0)
    bank=PrototypeBank(2,4);prob,e,usable=bank(torch.zeros(1,2,4))
    assert torch.isfinite(prob).all() and not usable.any() and e.count_nonzero()==0
    bank.temperature.zero_()
    with pytest.raises(ValueError):bank(torch.ones(1,2,4))
    p,x,g,v=provider_fixture();empty=replace(v,valid_mask=torch.zeros_like(v.valid_mask))
    result=p.forward_single('optical',x,g,empty)
    assert result.probabilities.count_nonzero()==0 and not result.available_mask.any()
    with pytest.raises(ValueError):DualBranchProvider(space(),in_channels=4,hidden=8,embedding_dim=4,groups=2,prototype_dropout=.5)
    p=DualBranchProvider(space('latent_topics'),in_channels=4,hidden=8,embedding_dim=4,groups=2,prototype_dropout=.999)
    assert torch.isfinite(p.forward_single('sar',x,g,v).probabilities).all()


@pytest.mark.parametrize('bad',['nan','inf','negative','sum','k','invalid_class','available_outside','uncertainty'])
def test_semantic_output_content_validation(bad):
    grid,mask,_=fixture();output=semantics(grid,mask);p=output.probabilities.clone()
    if bad=='nan':p[0,0,0]=float('nan')
    if bad=='inf':p[0,0,0]=float('inf')
    if bad=='negative':p[0,0]=torch.tensor([-1.,2.])
    if bad=='sum':p[0,0]=torch.tensor([.2,.2])
    if bad=='k':p=p[:,:,:1]
    output=replace(output,probabilities=p)
    if bad=='invalid_class':output=replace(output,available_mask=torch.zeros_like(output.available_mask))
    if bad=='available_outside':output=replace(output,valid_mask=torch.zeros_like(output.valid_mask))
    if bad=='uncertainty':output=replace(output,uncertainty=torch.full_like(output.valid_mask,2.,dtype=torch.float))
    with pytest.raises(ValueError):output.validate()


def test_precomputed_space_and_grid_identity_not_only_shapes():
    grid,mask,_=fixture();output=semantics(grid,mask)
    binding=ImageBinding(('test-image',),'optical','fixture-preprocessing-v1')
    output=replace(output,image_binding=binding)
    provider=PrecomputedProvider(space(),output)
    assert provider.provide(output,grid,mask,binding=binding) is output
    with pytest.raises(ValueError,match='space'):provider.provide(replace(output,semantic_space_metadata=replace(space(),version='v2')),grid,mask,binding=binding)
    wrong=GridMetadata((8,8),(4,4),(12,12),(1,2),(8,8),(8,8),(0,0,0,0))
    with pytest.raises(ValueError,match='coordinate'):provider.provide(replace(output,grid_metadata=wrong),grid,mask,binding=binding)
    with pytest.raises(ValueError):SyntheticProvider(space('latent_topics'))
    assert provider.forward_single('optical',None,grid,align_validity(torch.ones(1,8,8,dtype=torch.bool),grid),binding=binding) is output


def test_boundaries_are_four_neighbors_and_js_zeros_are_stable():
    grid,mask,_=fixture(h=2,w=3)
    output=semantics(grid,mask,torch.tensor([[[0,0,1],[0,0,1]]]))
    edge=output.boundaries()
    assert torch.equal(edge.horizontal,torch.tensor([[[0.,1.],[0.,1.]]]))
    assert edge.vertical.count_nonzero()==0
    assert js_divergence(torch.tensor([1.,0.]),torch.tensor([0.,1.]))==pytest.approx(math.log(2))


def test_class_losses_ignore_unknown_labels_and_empty_gradients():
    p,x,g,v=provider_fixture('explicit_classes')
    o=p.forward_single('optical',x,g,v);s=p.forward_single('sar',x,g,v)
    labels=torch.full(o.valid_mask.shape,10,dtype=torch.long);labels[0,0]=255
    active=torch.ones_like(o.valid_mask)
    loss=bilateral_class_ce(o,s,labels,labels,active,active)
    assert loss.count==28 and torch.isfinite(loss.value)
    loss.value.backward()
    for name,param in p.named_parameters():assert param.grad is not None and torch.isfinite(param.grad).all(),name
    bad=labels.clone();bad[0,1]=999
    with pytest.raises(ValueError,match='mapping'):masked_class_ce(o,bad,active)
    o=p.forward_single('optical',x,g,v)
    empty=masked_class_ce(o,torch.full_like(labels,255),active)
    assert empty.count==0 and empty.value==0;empty.value.backward()
    with pytest.raises(ValueError):masked_class_ce(replace(o,semantic_space_metadata=space()),labels,active)


def test_reliable_pair_mask_is_explicit_and_js_allows_constant_solution():
    grid,mask,_=fixture(h=1,w=3);o=semantics(grid,mask)
    s=semantics(grid,mask,torch.tensor([[[0,1,0]]]))
    pairs=torch.tensor([[[0,0],[1,1],[2,2]]]);reliable=torch.tensor([[True,False,True]])
    js=fixture_paired_js(o,s,pairs,reliable);assert js.count==2 and js.value==0
    assert fixture_paired_js(o,s,pairs,torch.ones_like(reliable)).value>0
    assert fixture_paired_js(o,o,pairs,torch.ones_like(reliable)).value==0
    p,x,g,v=provider_fixture();out=p.forward_single('optical',x,g,v)
    ids=torch.arange(15);pair=torch.stack([ids,ids],-1)[None]
    empty=fixture_paired_js(out,out,pair,torch.zeros(1,15,dtype=torch.bool));assert empty.count==0;empty.value.backward()
    with pytest.raises(ValueError):fixture_paired_js(o,s,torch.tensor([[[0,3]]]),torch.ones(1,1,dtype=torch.bool))


def test_explicit_contrast_negatives_and_optional_batch_regularizers():
    p,x,g,v=provider_fixture();o=p.forward_single('optical',x,g,v);s=p.forward_single('sar',x,g,v)
    ids=torch.arange(15);pairs=torch.stack([ids,ids],-1)[None];reliable=torch.ones(1,15,dtype=torch.bool)
    neg=((ids+1)%15)[None,:,None]
    loss=embedding_contrast(o,s,pairs,reliable,neg,torch.ones_like(neg,dtype=torch.bool))
    assert loss.count==15 and torch.isfinite(loss.value)
    none=embedding_contrast(o,s,pairs,reliable,neg[:,:,:0],torch.ones_like(neg[:,:,:0],dtype=torch.bool))
    assert none.count==0 and none.value==0
    with pytest.raises(ValueError):embedding_contrast(o,s,pairs,reliable,ids[None,:,None],torch.ones_like(neg,dtype=torch.bool))
    occupancy=batch_occupancy_regularizer(o);variance=embedding_variance_regularizer(o)
    assert occupancy.count==variance.count==15 and torch.isfinite(occupancy.value+variance.value)
    (loss.value+occupancy.value+variance.value).backward()
    for name,param in p.named_parameters():assert param.grad is not None and torch.isfinite(param.grad).all(),name
    stats=semantic_statistics(o)
    assert len(stats['hard_topic_occupancy'])==2 and 1<=stats['effective_topic_count']<=2.00001 and not stats['calibrated']


@pytest.mark.parametrize('mode',['uniform','structure','semantic'])
def test_partition_coverage_connectivity_cells_and_cache_unchanged(mode):
    torch.manual_seed(3);values=torch.randn(2,24,3,requires_grad=True)
    grid,mask,ref=fixture(h=4,w=6,b=2,features=values);before=values.detach().clone()
    cfg=CompressionConfig(mode,6,cell_hw=(4,6),uniform_block_hw=(2,2))
    result=LocalCompressor(cfg)(ref,mask,semantics(grid,mask) if mode=='semantic' else None)
    rep=result.representation;assert rep.budget==6 and rep.representative_valid_mask.all()
    assert rep.original_feature_reference is ref and torch.equal(before,values)
    assert_partition(rep,mask,cfg.cell_hw)
    rep.representative_features.square().sum().backward()
    assert values.grad is not None and torch.isfinite(values.grad).all()


def test_component_budget_lower_bound_and_invalid_members_never_bridge():
    mask=torch.tensor([[[1,0,1],[0,0,0],[1,0,1]]],dtype=torch.bool)
    _,mask,ref=fixture(h=3,w=3,mask=mask)
    with pytest.raises(ValueError,match='valid_positions=4, component_lower_bound=4, requested_budget=3'):
        LocalCompressor(CompressionConfig('structure',3,cell_hw=(3,3)))(ref,mask)
    result=LocalCompressor(CompressionConfig('structure',4,cell_hw=(3,3)))(ref,mask)
    assert_partition(result.representation,mask,(3,3))
    with pytest.raises(ValueError,match='requested_budget=5'):LocalCompressor(CompressionConfig('structure',5,cell_hw=(3,3)))(ref,mask)
    with pytest.raises(ValueError,match='valid_positions=0'):LocalCompressor(CompressionConfig('structure',1))(ref,torch.zeros_like(mask))


def test_deterministic_ties_nondivisible_cells_and_batch_csr_padding():
    grid,mask,ref=fixture(h=3,w=5,b=2);mask[1,0,0]=False
    result=LocalCompressor(CompressionConfig('structure',5,cell_hw=(2,3)))(ref,mask)
    other=LocalCompressor(CompressionConfig('structure',5,cell_hw=(2,3)))(ref,mask)
    assert torch.equal(result.representation.support_indices,other.representation.support_indices)
    assert torch.equal(result.representation.support_offsets,other.representation.support_offsets)
    assert result.representation.support_offsets[:,-1].tolist()==[15,14]
    assert result.representation.support_indices[1,-1]==-1
    assert_partition(result.representation,mask,(2,3))
    _,mask,ref=fixture(h=1,w=4)
    one=LocalCompressor(CompressionConfig('structure',2,cell_hw=(1,4)))(ref,mask)
    assert groups(one.representation)==[[0,1,2],[3]]  # lexicographic min member IDs break all-zero ties


def test_semantic_boundary_changes_groups_lambda_zero_and_homogeneous_control():
    grid,mask,ref=fixture(h=1,w=4)
    left=semantics(grid,mask,torch.tensor([[[0,0,1,1]]]))
    right=semantics(grid,mask,torch.tensor([[[0,1,1,1]]]))
    comp=LocalCompressor(CompressionConfig('semantic',2,cell_hw=(1,4),lambda_sem=1))
    a=comp(ref,mask,left);b=comp(ref,mask,right)
    assert groups(a.representation)==[[0,1],[2,3]]
    assert groups(b.representation)==[[0],[1,2,3]]
    structure=LocalCompressor(CompressionConfig('structure',2,cell_hw=(1,4)))(ref,mask)
    zero=LocalCompressor(CompressionConfig('semantic',2,cell_hw=(1,4),lambda_sem=0))(ref,mask,left)
    homogeneous=comp(ref,mask,semantics(grid,mask))
    assert groups(zero.representation)==groups(homogeneous.representation)==groups(structure.representation)
    forced=LocalCompressor(CompressionConfig('semantic',1,cell_hw=(1,4)))(ref,mask,left)
    assert forced.statistics['per_image'][0]['high_semantic_edges_merged']==1  # soft penalty, no hard veto
    permuted=replace(left,probabilities=left.probabilities.flip(-1),embeddings=left.embeddings.flip(-1))
    assert groups(comp(ref,mask,permuted).representation)==groups(a.representation)
    shuffled=spatial_shuffle_within_cells(left,(1,4),13)
    assert torch.equal(shuffled.probabilities.sort(dim=1).values,left.probabilities.sort(dim=1).values)


def test_semantic_missing_or_misaligned_never_falls_back_and_uniform_rejects():
    grid,mask,ref=fixture(h=2,w=4);comp=LocalCompressor(CompressionConfig('semantic',2,cell_hw=(2,4)))
    with pytest.raises(ValueError,match='requires legal semantics'):comp(ref,mask)
    out=semantics(grid,mask);p=out.probabilities.clone();p[:,0]=0
    available=out.available_mask.clone();available[:,0]=False
    with pytest.raises(ValueError,match='unavailable'):comp(ref,mask,replace(out,probabilities=p,available_mask=available))
    wrong=replace(grid,feature_hw=(4,2))
    with pytest.raises(ValueError,match='grid'):comp(ref,mask,replace(out,grid_metadata=wrong))
    broken=mask.clone();broken[:,0,0]=False
    with pytest.raises(ValueError,match='Uniform reference'):LocalCompressor(CompressionConfig('uniform',2,cell_hw=(2,4)))(ref,broken)
    with pytest.raises(ValueError,match='layout gives'):LocalCompressor(CompressionConfig('uniform',3,cell_hw=(2,4)))(ref,mask)


def test_aggregation_raw_means_anchor_and_near_zero_fallback():
    values=torch.tensor([[[2.,0.],[-2.,0.],[0.,0.],[0.,0.]]])
    grid,mask,ref=fixture(h=1,w=4,d=2,features=values)
    result=LocalCompressor(CompressionConfig('uniform',2,cell_hw=(1,4),uniform_block_hw=(1,2)))(ref,mask)
    assert torch.equal(result.representation.representative_features,torch.tensor([[[1.,0.],[0.,0.]]]))
    assert torch.equal(result.representation.representative_anchors,torch.tensor([[[1.5,.5],[5.5,.5]]]))
    assert result.statistics['fallbacks']==[dict(near_zero_mean=2,member_fallback=1,all_near_zero_zero_output=1)]
    values=torch.tensor([[[2.,0.],[0.,1.]]])
    _,mask,ref=fixture(h=1,w=2,d=2,features=values)
    rep=LocalCompressor(CompressionConfig('structure',1,cell_hw=(1,2)))(ref,mask).representation
    assert torch.allclose(rep.representative_features,torch.tensor([[[2/math.sqrt(5),1/math.sqrt(5)]]]),atol=1e-7,rtol=0)


def test_association_uses_reduced_features_only_different_budgets_and_guards():
    grid,mask,ref=fixture(h=2,w=4,features=torch.randn(1,8,3))
    o=LocalCompressor(CompressionConfig('structure',2,cell_hw=(2,4)))(ref,mask).representation
    s=LocalCompressor(CompressionConfig('structure',3,cell_hw=(2,4)))(ref,mask).representation
    shapes=[];original=torch.bmm
    def bmm(a,b):shapes.append((tuple(a.shape),tuple(b.shape)));return original(a,b)
    with patch('torch.bmm',side_effect=bmm):out=correlate_representations(o,s,torch.tensor(-2.),torch.tensor(0.))
    assert shapes==[((1,2,3),(1,3,3))] and out['coarse_correlation'].shape==(1,2,3)
    changed=correlate_representations(replace(o,representative_features=-o.representative_features),s,torch.tensor(-2.),torch.tensor(0.))
    assert not torch.equal(out['coarse_correlation'],changed['coarse_correlation'])
    a=associate_representatives(out,0,0.)
    with pytest.raises(NotImplementedError):IdentityLocalizer()(None,a,o,s)
    with pytest.raises(NotImplementedError):require_native_identity(out)
    recall=offline_support_recall(o,s,[a],torch.tensor([[[0,0],[1,1],[2,2]]]),torch.ones(1,3,dtype=torch.bool))
    assert recall[0]['denominator']==3 and recall[0]['potential_member_comparisons']>=0
    empty=replace(a,valid_mask=torch.zeros_like(a.valid_mask))
    recall=offline_support_recall(o,s,[empty],torch.tensor([[[0,0],[1,1],[2,2]]]),torch.ones(1,3,dtype=torch.bool))
    assert recall[0]['source_coverage']['selected_member_fraction']==0
    assert recall[0]['source_coverage']['partition_valid_member_fraction']==1
    assert recall[0]['hits']==0 and recall[0]['source_coverage']['selected_grid4x4_occupied']==0


def test_opt_in_pipeline_disabled_exact_no_semantic_module_and_frozen_backbone():
    cfg=load_t02_config();model=ModuleOneMatcher(cfg)
    assert model.semantic_provider is None and all(not p.requires_grad for p in model.matcher.parameters())
    model.train();assert not model.matcher.training
    mask=torch.ones(1,256,256,dtype=torch.bool);o=torch.rand(1,3,256,256);s=torch.rand(1,1,256,256)
    with torch.no_grad():
        a=model.predict(o,s,mask,mask);b=model.matcher.predict(o,s,mask,mask)
    for key in ['source','target','score','coarse_target']:assert torch.equal(a[0][key],b[0][key])
    model.semantic_provider=DualBranchProvider(space(),in_channels=64,hidden=8,embedding_dim=4,groups=2)
    with patch.object(model.semantic_provider,'forward_single',side_effect=AssertionError('semantic ran on identity')):
        model(o,s,mask,mask)
    config=ModuleOneConfig(True,CompressionConfig('uniform',256),CompressionConfig('uniform',128,uniform_block_hw=(2,4)))
    model=ModuleOneMatcher(cfg,config)
    with torch.no_grad():out=model(o,s,mask,mask)
    assert out['coarse_correlation'].shape==(1,256,128)
    assert all(x is None for x in out['semantic_outputs'])
    model.semantic_provider=DualBranchProvider(space(),in_channels=64,hidden=8,embedding_dim=4,groups=2)
    with patch.object(model.semantic_provider,'forward_single',side_effect=AssertionError('semantic ran in uniform control')):
        with torch.no_grad():model(o,s,mask,mask)
    with pytest.raises(NotImplementedError):model.predict(o,s,mask,mask)
    with pytest.raises(NotImplementedError):model.localize(out,model.associate(out,0))
    with pytest.raises(NotImplementedError):model.matching_loss(out)


def test_global_budget_does_not_allocate_equal_counts_per_cell():
    f=torch.tensor([[[1.,0.],[0.,1.],[-1.,0.],[0.,-1.],[1.,0.],[1.,0.],[1.,0.],[1.,0.]]])
    _,mask,ref=fixture(h=1,w=8,d=2,features=f)
    result=LocalCompressor(CompressionConfig('structure',4,cell_hw=(1,4)))(ref,mask)
    counts=[sum(g[0]<4 for g in groups(result.representation)),sum(g[0]>=4 for g in groups(result.representation))]
    assert counts==[3,1]


def test_every_greedy_choice_and_cost_matches_independent_exhaustive_reference():
    torch.manual_seed(93);f=torch.randn(1,12,3);grid,mask,ref=fixture(h=3,w=4,features=f)
    p=torch.rand(1,12,2);p=p/p.sum(-1,keepdim=True)
    semantic=SemanticOutput(p,p,mask.flatten(1),mask.flatten(1),grid,space()).validate()
    cfg=CompressionConfig('semantic',4,cell_hw=(2,3),lambda_sem=.7)
    result=LocalCompressor(cfg)(ref,mask,semantic)
    original={i:[i] for i in range(12)};metric=torch.nn.functional.normalize(f.double(),dim=-1)[0].numpy();prob=p[0].double().numpy()
    h,w=3,4;ch,cw=cfg.cell_hw
    for actual in result.statistics['per_image'][0]['merges']:
        choices=[]
        for a in sorted(original):
            for b in sorted(original):
                if a>=b:continue
                ay,ax=divmod(a,w);by,bx=divmod(b,w)
                if (ay//ch,ax//cw)!=(by//ch,bx//cw):continue
                touching=[]
                for i in original[a]:
                    for j in original[b]:
                        iy,ix=divmod(i,w);jy,jx=divmod(j,w)
                        if abs(iy-jy)+abs(ix-jx)==1:touching.append((i,j))
                if not touching:continue
                ma=metric[original[a]].mean(0);mb=metric[original[b]].mean(0)
                na,nb=len(original[a]),len(original[b]);cap=min(ch,h-ay//ch*ch)*min(cw,w-ax//cw*cw)
                feature=na*nb/(na+nb)*float(np.square(ma-mb).sum())/(4*cap)
                semantic_cost=0.
                for i,j in touching:
                    mid=(prob[i]+prob[j])/2
                    semantic_cost+=(np.sum(prob[i]*np.log(prob[i]/mid))+np.sum(prob[j]*np.log(prob[j]/mid)))/2/math.log(2)
                semantic_cost/=len(touching)
                choices.append((feature+.7*semantic_cost,a,b,feature,semantic_cost))
        best=min(choices)
        assert (actual['left_min_id'],actual['right_min_id'])==best[1:3]
        for name,expected in zip(['total_cost','feature_cost','semantic_cost'],[best[0],best[3],best[4]]):
            assert actual[name]==pytest.approx(expected,abs=1e-12,rel=0)
        original[best[1]]=sorted(original[best[1]]+original.pop(best[2]))
    assert groups(result.representation)==[original[i] for i in sorted(original)]


def test_online_semantic_path_and_single_registered_prototype_bank():
    cfg=load_t02_config();provider=DualBranchProvider(space(),in_channels=64,hidden=8,embedding_dim=4,groups=2)
    config=ModuleOneConfig(True,CompressionConfig('semantic',256),CompressionConfig('semantic',128))
    model=ModuleOneMatcher(cfg,config,provider,sar_provider=provider)
    assert [k for k in model.state_dict() if 'prototypes' in k]==['semantic_provider.prototype_bank.prototypes']
    mask=torch.ones(1,256,256,dtype=torch.bool)
    with torch.no_grad():out=model(torch.rand(1,3,256,256),torch.rand(1,1,256,256),mask,mask)
    assert out['coarse_correlation'].shape==(1,256,128)
    assert all(s.semantic_space_metadata.initialization=='synthetic_fixture' for s in out['semantic_outputs'])
    assert all(r.group_sizes.sum()==1024 for r in out['compression_results'])
    with pytest.raises(NotImplementedError):require_native_identity(out)

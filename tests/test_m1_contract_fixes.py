"""Regressions for cell capacity, dropout consistency, and cache image identity."""
from dataclasses import replace
from unittest.mock import patch
import math
import pytest
import torch
from sglm.m1.semantic import ImageBinding,PrecomputedProvider,DualBranchProvider,image_content_hashes
from sglm.m1.losses import paired_js
from sglm.m1.pipeline import ModuleOneMatcher,ModuleOneConfig
from sglm.m1.compression import CompressionConfig,LocalCompressor
from sglm.t02.data import load_t02_config
from test_semantic_compression_m1 import fixture,semantics,space,provider_fixture,assert_partition,fixture_paired_js


def test_default_cells_are_64_cells_of_16_members_and_normalization_changes():
    cfg=CompressionConfig('structure',64)
    assert cfg.cell_hw==(4,4)
    _,mask,ref=fixture(h=32,w=32)
    result=LocalCompressor(cfg)(ref,mask)
    assert result.group_sizes.tolist()==[[16]*64]
    assert_partition(result.representation,mask,(4,4))
    with pytest.raises(ValueError,match='component_lower_bound=64'):
        LocalCompressor(replace(cfg,budget=63))(ref,mask)
    # Same two member vectors: normalization is capacity 16 versus 64.
    features=torch.zeros(1,64,2);features[0,:,0]=1;features[0,1]=torch.tensor([0.,1.])
    _,mask,ref=fixture(h=8,w=8,d=2,features=features)
    for cell,capacity in [((4,4),16),((8,8),64)]:
        result=LocalCompressor(CompressionConfig('structure',4 if cell==(4,4) else 1,cell_hw=cell))(ref,mask)
        first=next(m for m in result.statistics['per_image'][0]['merges'] if m['feature_cost']>0)
        # Recompute from original normalized members following the preceding merges.
        sets={i:[i] for i in range(64)}
        metric=torch.nn.functional.normalize(features.double(),dim=-1)[0]
        for merge in result.statistics['per_image'][0]['merges']:
            a,b=merge['left_min_id'],merge['right_min_id'];na,nb=len(sets[a]),len(sets[b])
            if merge is first:
                expected=na*nb/(na+nb)*float((metric[sets[a]].mean(0)-metric[sets[b]].mean(0)).square().sum())/(4*capacity)
                assert merge['feature_cost']==pytest.approx(expected,abs=1e-12,rel=0);break
            sets[a]=sets[a]+sets.pop(b)


def test_different_dropout_masks_same_embeddings_have_zero_clean_pair_js():
    p,x,g,v=provider_fixture('latent_topics');p.prototype_bank.prototype_dropout=.5;p.train()
    p.heads['sar'].load_state_dict(p.heads['optical'].state_dict())
    with patch('torch.rand',return_value=torch.tensor([.9,.1])):
        optical=p.forward_single('optical',x,g,v)
    with patch('torch.rand',return_value=torch.tensor([.1,.9])):
        sar=p.forward_single('sar',x,g,v)
    assert optical.prototype_dropout_applied and sar.prototype_dropout_applied
    assert not torch.equal(optical.probabilities,sar.probabilities)
    assert torch.equal(optical.embeddings,sar.embeddings)
    assert torch.equal(optical.consistency_probabilities,sar.consistency_probabilities)
    from sglm.m1.semantic import js_divergence
    assert torch.allclose(js_divergence(optical.probabilities,sar.probabilities),torch.full((1,15),math.log(2)),atol=1e-7,rtol=0)
    ids=torch.arange(15);pairs=torch.stack([ids,ids],-1)[None]
    loss=fixture_paired_js(optical,sar,pairs,torch.ones(1,15,dtype=torch.bool))
    assert loss.count==15 and loss.value==0 and loss.statistics['distribution']=='pre_prototype_dropout'
    loss.value.backward()
    assert p.prototype_bank.prototypes.grad is not None and torch.isfinite(p.prototype_bank.prototypes.grad).all()
    with pytest.raises(ValueError,match='undropped'):
        replace(optical,consistency_probabilities=None).validate()
    p.zero_grad(set_to_none=True)
    with patch('torch.rand',return_value=torch.tensor([.9,.1])):different_o=p.forward_single('optical',x,g,v)
    with patch('torch.rand',return_value=torch.tensor([.1,.9])):different_s=p.forward_single('sar',x+torch.randn_like(x),g,v)
    different_loss=fixture_paired_js(different_o,different_s,pairs,torch.ones(1,15,dtype=torch.bool))
    assert torch.equal(different_loss.value,js_divergence(different_o.consistency_probabilities,different_s.consistency_probabilities).mean())
    different_loss.value.backward()
    assert p.prototype_bank.prototypes.grad.norm()>0
    assert all(any(param.grad is not None and param.grad.norm()>0 for param in p.heads[m].parameters()) for m in ['optical','sar'])
    p.eval();out=p.forward_single('optical',x,g,v)
    assert not out.prototype_dropout_applied and torch.equal(out.probabilities,out.consistency_probabilities)


@pytest.mark.parametrize('mismatch',['sample','modality','preprocessing','hash','missing'])
def test_same_grid_mask_wrong_cache_image_binding_is_rejected(mismatch):
    grid,mask,_=fixture();binding=ImageBinding(('image-A',),'optical','crop-resize-radiometry-v1',('a'*64,))
    output=replace(semantics(grid,mask),image_binding=binding)
    provider=PrecomputedProvider(space(),output)
    expected=binding
    if mismatch=='sample':expected=replace(binding,sample_ids=('image-B',))
    if mismatch=='modality':expected=replace(binding,modality='sar')
    if mismatch=='preprocessing':expected=replace(binding,preprocessing_id='different-radiometry-v2')
    if mismatch=='hash':expected=replace(binding,input_sha256=('b'*64,))
    if mismatch=='missing':output=replace(output,image_binding=None)
    with pytest.raises(ValueError,match='binding mismatch'):
        provider.provide(output,grid,mask,binding=expected)


def test_cached_provider_requires_request_and_same_provider_not_shared_between_modalities():
    grid,mask,_=fixture();binding=ImageBinding(('image-A',),'optical','native-v1')
    output=replace(semantics(grid,mask),image_binding=binding);provider=PrecomputedProvider(space(),output)
    with pytest.raises(ValueError,match='explicit sample'):
        provider.forward_single('optical',None,grid,None)
    cfg=ModuleOneConfig(True,CompressionConfig('semantic',256),CompressionConfig('semantic',128))
    model=ModuleOneMatcher(load_t02_config(),cfg,provider)
    image=torch.zeros(1,3,256,256);sar=torch.zeros(1,1,256,256);valid=torch.ones(1,256,256,dtype=torch.bool)
    with pytest.raises(ValueError,match='explicit SAR provider'):model(image,sar,valid,valid)


def test_pipeline_verifies_actual_content_hash_and_caller_modalities():
    cfg=ModuleOneConfig(True,CompressionConfig('uniform',256),CompressionConfig('uniform',128,uniform_block_hw=(2,4)))
    model=ModuleOneMatcher(load_t02_config(),cfg)
    optical=torch.zeros(1,3,256,256);sar=torch.zeros(1,1,256,256);valid=torch.ones(1,256,256,dtype=torch.bool)
    bindings=(ImageBinding(('sample',),'optical','native-v1',image_content_hashes(optical)),
              ImageBinding(('sample',),'sar','native-v1',image_content_hashes(sar)))
    with torch.no_grad():out=model(optical,sar,valid,valid,image_bindings=bindings)
    assert out['coarse_correlation'].shape==(1,256,128)
    changed=optical.clone();changed[0,0,0,0]=1
    with pytest.raises(ValueError,match='content hash'):model(changed,sar,valid,valid,image_bindings=bindings)
    with pytest.raises(ValueError,match='modality'):model(optical,sar,valid,valid,image_bindings=bindings[::-1])


def test_correctly_bound_two_image_caches_work_in_pipeline_and_wrong_sample_fails():
    from sglm.m1.grid import GridMetadata
    grid=GridMetadata.native((256,256),(32,32));coarse_valid=torch.ones(1,32,32,dtype=torch.bool)
    optical=torch.zeros(1,3,256,256);sar=torch.ones(1,1,256,256);pixel_valid=torch.ones(1,256,256,dtype=torch.bool)
    bindings=(ImageBinding(('pair-A',),'optical','float32/native/v1',image_content_hashes(optical)),
        ImageBinding(('pair-A',),'sar','float32/native/v1',image_content_hashes(sar)))
    outputs=[replace(semantics(grid,coarse_valid),image_binding=b) for b in bindings]
    cfg=ModuleOneConfig(True,CompressionConfig('semantic',256),CompressionConfig('semantic',128))
    model=ModuleOneMatcher(load_t02_config(),cfg,PrecomputedProvider(space(),outputs[0]),sar_provider=PrecomputedProvider(space(),outputs[1]))
    with torch.no_grad():out=model(optical,sar,pixel_valid,pixel_valid,image_bindings=bindings)
    assert out['coarse_correlation'].shape==(1,256,128)
    assert [s.image_binding for s in out['semantic_outputs']]==list(bindings)
    wrong=(replace(bindings[0],sample_ids=('pair-B',)),bindings[1])
    with pytest.raises(ValueError,match='binding mismatch'):model(optical,sar,pixel_valid,pixel_valid,image_bindings=wrong)


def test_batch_cache_identity_includes_order_and_validates_hashes():
    grid,mask,_=fixture(b=2)
    binding=ImageBinding(('a','b'),'sar','native-v1')
    out=replace(semantics(grid,mask),image_binding=binding)
    with pytest.raises(ValueError,match='binding mismatch'):
        PrecomputedProvider(space()).provide(out,grid,mask,binding=replace(binding,sample_ids=('b','a')))
    with pytest.raises(ValueError):ImageBinding(('a',),'sar','native-v1',('not-a-hash',))

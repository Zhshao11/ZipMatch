"""Pin the CURRENT lack of a semantic->representative training path; no new loss."""
import torch
from sglm.m1.compression import CompressionConfig,LocalCompressor
from sglm.m1.semantic import SemanticOutput
from sglm.m1.losses import paired_js
from test_semantic_compression_m1 import fixture,space


def test_representatives_have_no_gradient_to_semantics_with_frozen_descriptors():
    logits=torch.randn(1,16,2,requires_grad=True);prob=logits.softmax(-1)
    grid,mask,ref=fixture(features=torch.randn(1,16,3))
    sem=SemanticOutput(prob,prob,mask.flatten(1),mask.flatten(1),grid,space(),consistency_probabilities=prob).validate()
    result=LocalCompressor(CompressionConfig('semantic',4))(ref,mask,sem)
    assert sem.probabilities.requires_grad
    assert not result.representation.representative_features.requires_grad
    assert logits.grad is None


def test_aggregation_gradient_reaches_only_descriptor_fixture_not_semantic_logits():
    descriptors=torch.randn(1,16,3,requires_grad=True);logits=torch.randn(1,16,2,requires_grad=True);prob=logits.softmax(-1)
    grid,mask,ref=fixture(features=descriptors)
    sem=SemanticOutput(prob,prob,mask.flatten(1),mask.flatten(1),grid,space()).validate()
    rep=LocalCompressor(CompressionConfig('semantic',4))(ref,mask,sem).representation
    metric=(rep.representative_features*torch.arange(12).reshape(1,4,3)).sum()
    feature_gradient,semantic_gradient=torch.autograd.grad(metric,[descriptors,logits],allow_unused=True)
    assert feature_gradient is not None and feature_gradient.norm()>0 and torch.isfinite(feature_gradient).all()
    assert semantic_gradient is None  # diagnostic fixture; production matcher stays frozen


def test_no_reliable_real_pairs_produce_zero_evidence_and_zero_gradient():
    grid,mask,_=fixture();logits=torch.randn(1,16,2,requires_grad=True);prob=logits.softmax(-1)
    sem=SemanticOutput(prob,prob,mask.flatten(1),mask.flatten(1),grid,space(),consistency_probabilities=prob).validate()
    ids=torch.arange(16);pairs=torch.stack([ids,ids],-1)[None]
    result=paired_js(sem,sem,pairs,torch.zeros(1,16,dtype=torch.bool))
    gradient,=torch.autograd.grad(result.value,logits)
    assert result.count==0 and result.value==0 and gradient.count_nonzero()==0

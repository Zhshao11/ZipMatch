import inspect
from dataclasses import replace
from unittest.mock import patch
import numpy as np
import pytest
import torch
from sglm.identity import Coordinates,OriginalFeatureReference,RepresentativeAssociations
from sglm.m1.minimal_bucket import BucketBuilder
from sglm.m1.minimal_pipeline import FrozenRecoveryMatcher
from sglm.m1.recovery import RecoveryConfig,recover_members
from sglm.m1.semantic import ImageBinding,image_content_hashes
from sglm.t02.data import load_t02_config
from sglm.b_loss_diagnosis import (stage_sets,stage_counts,filter_records,serial_record,ratio,
                                   capture_stages,replay_local_selection,assert_replay_equal,owner_map)
from sglm.b_loss_offline import (nominal_grid,greedy_candidate_diagnosis,greedy_member_diagnosis,
                                refinement_stats,residuals,grid_xy,domain_correspondences)


def pack(h=2,w=2,descriptors=None):
    d=torch.eye(h*w)[None] if descriptors is None else descriptors
    mask=torch.ones(1,h*8,w*8,dtype=torch.bool)
    ref=OriginalFeatureReference(d,torch.randn(1,16,h*4,w*4),Coordinates.native((h*8,w*8),(h,w),mask),Coordinates.native((h*8,w*8),(h*4,w*4),mask))
    return BucketBuilder().build(ref,torch.ones(1,h,w,dtype=torch.bool),'strict')


def assoc(source,target):
    n=len(source)
    return RepresentativeAssociations(0,torch.tensor(source,dtype=torch.long),torch.tensor(target,dtype=torch.long),torch.ones(n),torch.ones(n,dtype=torch.bool),torch.arange(n))


def test_correct_domain_absent_fixed_G_not_output_dependent():
    G={(0,0),(1,1)};owners=[np.array([0,1]),np.array([0,1])]
    sets,unexpected=stage_sets(G,owners,{(0,0)},{(0,0)},{(0,0)},{(0,0)})
    assert stage_counts(sets)['unique_losses']==[1,0,0,0]
    assert not any(unexpected.values()) and len(sets[0])==2


def test_domain_covered_but_local_mutual_wrong():
    p=pack(descriptors=torch.eye(4)[None]);q=pack(descriptors=torch.eye(4).flip(0)[None]);a=assoc([0],[0]);r=replay_local_selection((p,q),a,torch.tensor([0]),RecoveryConfig())
    assert {(x['source'],x['target']) for x in r['S3']}=={(0,3),(1,2),(2,1),(3,0)}
    G={(i,i) for i in range(4)};owners=[owner_map(p),owner_map(q)]
    ss,_=stage_sets(G,owners,{(0,0)},{(0,0)},{(x['source'],x['target']) for x in r['S3']},{(x['source'],x['target']) for x in r['final']})
    assert stage_counts(ss)['unique_losses']==[0,0,4,0]


def test_conflict_unique_loss_and_duplicate_record_not_unique_loss():
    a=serial_record(0,0,0,.9,0,0,0);b=serial_record(0,1,1,.8,0,1,1)
    result=filter_records([a,dict(a),b],10,10)
    assert len(result['final'])==1
    assert [r['reason'] for r in result['removed']]==['duplicate_record','member_conflict']
    assert set((r['source'],r['target']) for r in [a,dict(a)])=={(0,0)}


def test_hard_budget_actual_stage_loss():
    G={(0,0),(1,1)};owners=[np.array([0,1]),np.array([0,1])]
    ss,_=stage_sets(G,owners,{(0,0),(1,1)},{(0,0)},{(0,0)},{(0,0)})
    assert stage_counts(ss)['unique_losses']==[0,1,0,0]
    r=[serial_record(i,i,0,1-i*.1,0,0,0) for i in range(4)]
    f=filter_records(r,3,2)
    assert len(f['p_kept'])==3 and len(f['final'])==2
    assert {r['reason'] for r in f['removed']}=={'p_budget','f_budget'}


def test_score_norm_filter_disjoint_from_mutual():
    good=serial_record(0,0,0,.2,0,0,0);bad=serial_record(1,1,0,-.1,0,0,0,False)
    f=filter_records([good,bad],3,3)
    assert len(f['score_kept'])==1 and f['removed'][0]['reason']=='score_or_norm_filter'


def test_refinement_improve_worsen_equal_invalid_and_zero_denominators():
    r=refinement_stats([4.,1.,2.,0.],[2.,4.,2.,1.],[True,True,True,False],[True,True,False,False])
    all_=r['all_attempted'];assert (all_['improved'],all_['worsened'],all_['unchanged'],all_['invalid'])==(1,1,1,1)
    assert all_['before']['pass3']==2/3 and all_['after']['pass3']==2/3
    assert ratio(0,0) is None
    sets,_=stage_sets(set(),[np.array([]),np.array([])],set(),set(),set(),set())
    assert stage_counts(sets)['end_to_end']==[None]*4
    empty=refinement_stats([],[],[],[]);assert empty['all_valid_output']['before']['median_px'] is None


def test_nominal_grid_exact_history_quantization_mask_and_many_to_one():
    p=pack(32,32,torch.randn(1,1024,2));identity=np.array([[1,0,0],[0,1,0]],np.float32)
    G,exc,proj=nominal_grid((p,p),identity)
    assert G=={(i,i) for i in range(1024)} and exc['included']==1024
    shift=identity.copy();shift[0,2]=4
    G,exc,_=nominal_grid((p,p),shift)
    assert (0,1) in G and exc['outside_fov']==32 # floor boundary, not 3/5 threshold
    small=identity*.5;G,exc,_=nominal_grid((p,p),small)
    assert exc['excess_source_queries_sharing_target']>0
    assert len({u for u,v in G})==len(G) # multiple sources retained, no pair dedup loss
    p.original_valid[0,0]=False
    _,exc,_=nominal_grid((p,p),identity);assert exc['source_invalid']==1


def test_aux_candidates_respect_actual_E_C_and_two_sided_conflicts():
    p=pack(4,4);G={(i,i) for i in range(16)};owners=[owner_map(p),owner_map(p)]
    domain_G=domain_correspondences(G,owners)
    selected,audit=greedy_candidate_diagnosis(domain_G,(p,p),np.eye(2,3),2,16)
    assert len(selected)==1 and audit['comparisons']==16
    assert len({a for a,b in selected})==len(selected)==len({b for a,b in selected})
    selected,audit=greedy_candidate_diagnosis(domain_G,(p,p),np.eye(2,3),0,0)
    assert selected==[]


def test_aux_members_cap_true_grid_coordinates_and_one_to_one():
    p=pack();a=assoc([0],[0]);r=replay_local_selection((p,p),a,torch.tensor([0]),RecoveryConfig())
    selected=greedy_member_diagnosis(r['all_edges'],np.eye(2,3),2)
    assert [(x['source'],x['target']) for x in selected]==[(0,0),(1,1)]
    assert len({x['source'] for x in selected})==len({x['target'] for x in selected})==2
    assert np.array_equal(grid_xy([0,33]),[[3.5,3.5],[11.5,11.5]])
    assert np.array_equal(residuals(grid_xy([0]),grid_xy([0]),np.eye(2,3)),[0])


def test_replay_exact_original_recovery_and_no_mutation():
    p=pack(4,4);a=assoc([0,1,2],[0,1,2]);cfg=RecoveryConfig(p_max=3,f_max=2)
    before=p.representation.original_feature_reference.descriptors.clone()
    r=replay_local_selection((p,p),a,torch.tensor([0,1,2]),cfg)
    recovered=recover_members(p,p,a,cfg);assert_replay_equal(r,recovered)
    assert torch.equal(before,p.representation.original_feature_reference.descriptors)


def test_unexpected_stage_output_reported_separately():
    ss,unexpected=stage_sets({(0,0)},[np.array([0,1]),np.array([0,1])],{(0,0)},{(0,0)},{(1,1)},{(1,1)})
    assert unexpected['S3_pairs_outside_S2']==[(1,1)]
    assert len(ss[2])==1 and len(ss[3])==0


def test_production_signature_has_no_ground_truth_and_off_on_outputs_exact():
    signature=inspect.signature(FrozenRecoveryMatcher.forward)
    assert not any(k in signature.parameters for k in ['gt','matrix','A_forward','G','ground_truth'])
    model=FrozenRecoveryMatcher(load_t02_config(),'B')
    o=torch.rand(1,3,256,256);s=torch.rand(1,1,256,256);mask=torch.ones(1,256,256,dtype=torch.bool)
    bindings=(ImageBinding(('test',),'optical','native',image_content_hashes(o)),ImageBinding(('test',),'sar','native',image_content_hashes(s)))
    with torch.inference_mode():
        plain=model(o,s,mask,mask,image_bindings=bindings,trace=True)
        with capture_stages() as capture:observed=model(o,s,mask,mask,image_bindings=bindings,trace=True)
    for key in ['source','target','score','source_member_ids','target_member_ids','candidate_domains_source','candidate_domains_target']:
        assert torch.equal(plain[key],observed[key])
    assert plain['counts']==observed['counts']
    with pytest.raises(TypeError):model(o,s,mask,mask,image_bindings=bindings,A_forward=np.eye(2,3))
    replay=replay_local_selection(capture['packs'],capture['associations'],capture['select_support_pairs'][0],model.recovery_config)
    assert_replay_equal(replay,capture['recover_members'])

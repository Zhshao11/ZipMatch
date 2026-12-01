import inspect
import numpy as np
from sglm.b_loss_diagnosis import serial_record
from sglm.b_loss_offline import greedy_member_diagnosis
from sglm.oracle_ranking_controls import gt_rank_without_uniqueness,descriptor_rank_greedy,member_quality


def edge(u,v,score=.5):return serial_record(u,v,0,score,0,0,0)


def test_E1_allows_both_source_and_target_reuse_but_no_duplicate_edge():
    edges=[edge(0,0),edge(0,1),edge(1,0),edge(1,1)]
    selected=gt_rank_without_uniqueness(edges,np.eye(2,3),4)
    assert len(selected)==4 and len({r['source'] for r in selected})==2 and len({r['target'] for r in selected})==2
    assert len(gt_rank_without_uniqueness(edges+[dict(edges[0])],np.eye(2,3),5))==4


def test_E1_E2_use_same_error_order_and_quota_different_uniqueness():
    edges=[edge(0,0,.5),edge(1,0,.4),edge(0,1,.3),edge(1,1,.2)]
    matrix=np.array([[0,0,3.5],[0,0,3.5]])
    e1=gt_rank_without_uniqueness(edges,matrix,2);e2=greedy_member_diagnosis(edges,matrix,2)
    assert [(r['source'],r['target']) for r in e1]==[(0,0),(1,0)]
    assert [(r['source'],r['target']) for r in e2]==[(0,0),(1,1)]
    assert len(e1)==len(e2)==2


def test_E3_descriptor_order_and_one_to_one_no_ground_truth():
    edges=[edge(0,0,.9),edge(0,1,.8),edge(1,0,.85),edge(1,1,.1)]
    selected=descriptor_rank_greedy(edges,2)
    assert [(r['source'],r['target']) for r in selected]==[(0,0),(1,1)]
    assert set(inspect.signature(descriptor_rank_greedy).parameters)=={'edges','quota'}
    assert selected==descriptor_rank_greedy(list(reversed(edges)),2)


def test_metric_unique_pair_purity_and_two_recall_denominators():
    rows=[edge(0,0),edge(0,1),edge(1,1)]
    q=member_quality(rows,{(0,0),(1,1),(2,2),(3,3)},np.eye(2,3),{(0,0),(1,1)})
    assert q['nominal_purity']==2/3 and q['nominal_recall_global']==.5 and q['nominal_recall_within_S2']==1.
    assert q['source_reuse']['reuse_slots']==1 and q['target_reuse']['reuse_slots']==1


def test_spatial_coverage_uses_unique_endpoints_and_correct_subset():
    rows=[edge(0,0),edge(0,1),edge(31,31),edge(992,992),edge(1023,1023)]
    q=member_quality(rows,{(0,0),(31,31),(992,992),(1023,1023)},np.eye(2,3),set())
    assert q['coverage_all']['source']['count']==4 and q['coverage_all']['target']['count']==5
    assert q['coverage_nominal_correct']['source']['hull_area_fraction']>.9
    assert q['coverage_nominal_correct']['target']['grid_4x4_occupied']==4


def test_empty_zero_denominators_invalid_edges_and_short_quota():
    q=member_quality([],set(),np.eye(2,3),set())
    assert q['nominal_purity'] is None and q['nominal_recall_global'] is None
    assert q['coarse_error_all']['median_px'] is None and q['coverage_all']['source']['count']==0
    invalid=edge(1,1);invalid['allowed']=False
    assert gt_rank_without_uniqueness([invalid],np.eye(2,3),2)==[]
    assert descriptor_rank_greedy([invalid],2)==[]
    assert gt_rank_without_uniqueness([edge(0,0)],np.eye(2,3),0)==[]

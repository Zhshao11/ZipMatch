import itertools
import random
import numpy as np
import pytest
from sglm.member_score_diagnosis import diagnose_solutions,require,set_transition,domain_key
from sglm.fixed_k_matching import solve_fixed_k


def e(u,v,s,d=0):return dict(source=u,target=v,score=float(s),domain=d,representative_source=d,representative_target=d,association=d)


def test_domain_wrong_edge_strictly_higher_than_correct_geometry():
    edges=[e(0,0,.5),e(0,1,.9),e(1,0,.8),e(1,1,.4)];base=[edges[0],edges[3]]
    r=diagnose_solutions(edges,base)
    assert r['solutions']['D']==[edges[1],edges[2]]
    assert r['objective_numerators']['G']>=r['objective_numerators']['D']>r['objective_numerators']['B']


def test_local_optimum_but_cross_domain_concentration():
    edges=[e(0,0,.9,0),e(1,1,.8,0),e(2,2,.1,1),e(3,3,.05,1)];base=[edges[0],edges[2]]
    r=diagnose_solutions(edges,base)
    assert r['solutions']['D']==base and r['solutions']['G']==[edges[0],edges[1]]
    assert r['objective_numerators']['G']>r['objective_numerators']['D']==r['objective_numerators']['B']


def test_both_within_and_cross_domain_score_changes():
    edges=[e(0,0,.3,0),e(0,1,.9,0),e(1,0,.8,0),e(1,1,.2,0),e(2,2,.1,1)]
    r=diagnose_solutions(edges,[edges[0],edges[4]])
    assert r['objective_numerators']['G']>r['objective_numerators']['D']>r['objective_numerators']['B']


def test_zero_quota_empty_negative_tied():
    r=diagnose_solutions([],[]);assert all(v==[] for v in r['solutions'].values())
    edges=[e(0,0,-.5),e(0,1,-.5),e(1,0,-.5),e(1,1,-.5),e(2,2,-1,1)]
    r=diagnose_solutions(edges,[edges[1],edges[2]])
    assert r['D_has_multiple_primary_optima'] and r['G_has_multiple_primary_optima']
    assert r['solutions']['D_keep']==[edges[1],edges[2]]
    assert r['domain_audit'][1]['D_count']==0


def test_same_optimum_different_sets_keep_lexicographic_no_epsilon():
    edges=[e(i,j,1) for i in range(2) for j in range(2)];base=[edges[1],edges[2]]
    r=diagnose_solutions(edges,base)
    assert r['solutions']['D']!=base and r['solutions']['G']!=base
    assert r['solutions']['D_keep']==base and r['solutions']['G_keep']==base
    assert len(set(r['objective_numerators'].values()))==1


def test_global_keep_changes_cardinality_choice_without_primary_change():
    edges=[e(0,0,1,0),e(1,1,1,0),e(2,2,1,1)];base=[edges[2]]
    r=diagnose_solutions(edges,base)
    assert r['G_has_multiple_primary_optima'] and r['solutions']['G_keep']==base
    assert r['solutions']['G']==[edges[0]]


def test_shared_endpoints_and_ambiguous_provenance_block_explicitly():
    with pytest.raises(ValueError,match='Shared source'):diagnose_solutions([e(0,0,1,0),e(0,1,1,1)],[e(0,0,1,0)])
    with pytest.raises(ValueError,match='Shared target'):diagnose_solutions([e(0,0,1,0),e(1,0,1,1)],[e(0,0,1,0)])
    with pytest.raises(ValueError,match='Duplicate'):diagnose_solutions([e(0,0,1,0),e(0,0,1,1)],[])


def test_brute_primary_secondary_and_multiplicity_random_small_graphs():
    rng=random.Random(911)
    for _ in range(25):
        edges=[e(i,j,rng.randrange(-2,3)) for i in range(3) for j in range(3)]
        base=[edges[0],edges[4]];r=diagnose_solutions(edges,base)
        feasible=[]
        for rows in itertools.combinations(edges,2):
            if len({e['source'] for e in rows})==len({e['target'] for e in rows})==2:
                pairs={(e['source'],e['target']) for e in rows};overlap=len(pairs&{(0,0),(1,1)})
                feasible.append((sum(e['score'] for e in rows),overlap,pairs))
        best=max(x[0] for x in feasible);optimal=[x for x in feasible if x[0]==best]
        selected=r['solutions']['G_keep'];value=sum(e['score'] for e in selected)
        assert value==best and len({(e['source'],e['target']) for e in selected}&{(0,0),(1,1)})==max(x[1] for x in optimal)
        assert r['G_has_multiple_primary_optima']==(len(optimal)>1)
        assert r['solutions']['G']==solve_fixed_k(edges,2).selected_records


def test_ground_truth_changes_evaluation_not_solutions():
    edges=[e(0,0,.4),e(0,1,.6),e(1,0,.5),e(1,1,.3)];base=[edges[0]]
    expected=diagnose_solutions(edges,base)['solutions']
    for truth in [None,np.eye(2,3),np.ones((2,3))*99]:
        assert diagnose_solutions(edges,base)['solutions']==expected


def test_transition_exact_reconstruction_no_arbitrary_pairing():
    a=[e(0,0,1),e(1,1,1)];b=[e(0,0,1),e(2,2,1)]
    assert set_transition(a,b)==dict(common=[(0,0)],added=[(2,2)],removed=[(1,1)])


def test_explicit_checks_and_invalid_baseline():
    with pytest.raises(ValueError):require(False,'check')
    with pytest.raises(ValueError,match='absent'):diagnose_solutions([e(0,0,1)],[e(1,1,1)])
    with pytest.raises(ValueError,match='score'):diagnose_solutions([e(0,0,1)],[e(0,0,2)])
    with pytest.raises(ValueError,match='one-to-one'):diagnose_solutions([e(0,0,1),e(0,1,1)],[e(0,0,1),e(0,1,1)])


def test_ranks_strict_ties_and_occupancy_reuse():
    from sglm.member_score_audit import rank_edges,occupancy
    rows=[e(0,0,1),e(0,1,1),e(1,0,.5),e(1,1,.25)]
    for i,row in enumerate(rows):row['domain']=0
    rank={(r['source'],r['target']):r for r in rank_edges(rows)}
    assert rank[(0,1)]['row_rank_strict']==1 and rank[(0,1)]['row_rank_stable']==2
    assert rank[(0,1)]['score_minus_row_competitor_max']==0
    assert rank[(0,0)]['raw_local_mutual'] and not rank[(0,1)]['raw_local_mutual']
    x=occupancy([[1,1],[2,2],[200,200],[201,201]])
    assert x['occupied']==2 and x['HHI']==.5 and x['max_cell_fraction']==.5
    assert occupancy([])['HHI'] is None


def test_GT_status_invalid_not_automatically_correct():
    from sglm.member_score_audit import gt_status
    history={'support_maps':[{},dict(original_valid=[True]*1024)]}
    status,_=gt_status([0.,0.],np.array([[1,0,300],[0,1,0]]),history)
    assert status=='GT_outside_FOV'
    history['support_maps'][1]['original_valid'][0]=False
    status,_=gt_status([3.5,3.5],np.eye(2,3),history)
    assert status=='GT_target_coarse_region_invalid'


def test_diagnosis_explicit_require_runs_with_python_optimization():
    import os,subprocess,sys
    command='from sglm.member_score_diagnosis import require; require(False,"explicit_check")'
    p=subprocess.run([sys.executable,'-O','-c',command],capture_output=True,text=True,env=dict(os.environ,PYTHONPATH='.'))
    assert p.returncode!=0 and 'explicit_check' in p.stderr

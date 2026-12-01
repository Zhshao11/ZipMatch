import itertools
import inspect
import math
import random
import pytest
from sglm.fixed_k_matching import solve_fixed_k,InfeasibleMatching,UnsupportedComponent,objective_numerator


def edge(u,v,s,domain=0):return dict(source=u,target=v,score=float(s),representative_source=domain,representative_target=domain,association=domain)


def brute(edges,K):
    values=[]
    for picked in itertools.combinations(edges,K):
        if len({r['source'] for r in picked})==len({r['target'] for r in picked})==K:values.append(math.fsum(r['score'] for r in picked))
    return max(values) if values else None


def test_all_K_dense_sparse_rectangular_vs_global_brute():
    rng=random.Random(432)
    for h,w in [(2,3),(3,2),(3,3),(4,2)]:
        for _ in range(8):
            rows=[edge(i,j,rng.randint(-10,10)/8) for i in range(h) for j in range(w) if rng.random()<.8]
            for k in range(min(h,w)+1):
                expected=brute(rows,k)
                if expected is None:
                    with pytest.raises(InfeasibleMatching):solve_fixed_k(rows,k)
                else:
                    actual=solve_fixed_k(rows,k);assert actual.cardinality==k and actual.objective==expected


def test_full_matching_then_topK_is_not_fixedK_optimum():
    rows=[edge(0,0,9),edge(0,1,8),edge(1,0,8),edge(1,1,0)]
    full=solve_fixed_k(rows,2);partial=solve_fixed_k(rows,1)
    assert full.objective==16 and max(r['score'] for r in full.selected_records)==8
    assert partial.objective==9 and [(r['source'],r['target']) for r in partial.selected_records]==[(0,0)]


def test_negative_all_negative_zero_and_exact_cardinality():
    for scores in [[-4,-2,-3,-9],[0,0,0,0]]:
        rows=[edge(i,j,scores[i*2+j]) for i in range(2) for j in range(2)]
        for k in [1,2]:assert solve_fixed_k(rows,k).objective==brute(rows,k)
    assert solve_fixed_k([],0).selected_records==[]


def test_infeasible_invalid_K_and_empty_sparse_forbidden():
    for k in [-1,1.0,True,None]:
        with pytest.raises(ValueError):solve_fixed_k([],k)
    with pytest.raises(InfeasibleMatching):solve_fixed_k([],1)
    with pytest.raises(InfeasibleMatching):solve_fixed_k([edge(0,0,1),edge(1,0,2)],2)
    r=solve_fixed_k([edge(0,1,-1),edge(1,2,-2)],2)
    assert {(e['source'],e['target']) for e in r.selected_records}=={(0,1),(1,2)}


def test_duplicate_nonfinite_invalid_ID_explicit_errors():
    with pytest.raises(ValueError,match='Duplicate'):solve_fixed_k([edge(0,0,1),edge(0,0,2)],1)
    for value in [float('nan'),float('inf'),-float('inf')]:
        with pytest.raises(ValueError,match='Nonfinite'):solve_fixed_k([edge(0,0,value)],1)
    with pytest.raises(ValueError,match='IDs'):solve_fixed_k([edge(-1,0,1)],1)


def test_ties_deterministic_without_objective_perturbation_and_provenance():
    rows=[edge(i,j,1,4) for i in range(3) for j in range(3)]
    reference=solve_fixed_k(rows,2)
    rng=random.Random(42)
    for _ in range(20):
        rng.shuffle(rows);result=solve_fixed_k(rows,2)
        assert result.selected_records==reference.selected_records and result.objective==2
        assert all(r['association']==4 and r['representative_source']==4 for r in result.selected_records)


def test_components_global_budget_moves_across_domains():
    rows=[edge(0,0,10,0),edge(1,1,9,0),edge(2,2,1,1),edge(3,3,.5,1)]
    result=solve_fixed_k(rows,2)
    assert {(r['source'],r['target']) for r in result.selected_records}=={(0,0),(1,1)}
    assert result.objective==19


def test_shared_members_merge_components_not_naive_domain_independence():
    rows=[edge(0,0,1,0),edge(1,0,2,1),edge(1,1,1,1)]
    result=solve_fixed_k(rows,2)
    assert len(result.component_audit)==1 and result.objective==2
    assert result.component_audit[0]['support_domains']==[(0,0),(1,1)]
    rows=[edge(i,0,1,i) for i in range(5)]
    with pytest.raises(UnsupportedComponent):solve_fixed_k(rows,1)


def test_exact_binary_float_encoding_no_quantization_even_tiny_difference():
    rows=[edge(0,0,1),edge(0,1,math.nextafter(1.,2.)),edge(1,0,-1e-300)]
    r=solve_fixed_k(rows,1)
    assert r.selected_records[0]['target']==1
    assert objective_numerator(r.selected_records,r.denominator_exponent)==r.objective_numerator


def test_baseline_feasible_lower_bound_and_GT_free_signature():
    rows=[edge(0,0,.1),edge(0,1,.9),edge(1,0,.8),edge(1,1,.2)]
    r=solve_fixed_k(rows,2)
    assert r.objective_numerator>=objective_numerator([rows[0],rows[3]],r.denominator_exponent)
    assert set(inspect.signature(solve_fixed_k).parameters)=={'edges','K'}
    assert solve_fixed_k(rows,2).selected_records==r.selected_records


def test_disconnected_frontiers_and_DP_match_whole_graph_brute_all_K():
    rows=[edge(0,0,.8,0),edge(0,1,.9,0),edge(1,0,.7,0),edge(1,1,-.5,0),edge(2,2,.6,1),edge(2,3,.1,1),edge(3,2,.2,1),edge(3,3,.5,1)]
    for k in range(5):assert solve_fixed_k(rows,k).objective==brute(rows,k)


def test_explicit_inference_default_and_member_score_coordinate_regression():
    import torch
    from sglm.m1.minimal_pipeline import FrozenRecoveryMatcher
    from sglm.m1.semantic import ImageBinding,image_content_hashes
    from sglm.t02.data import load_t02_config
    from sglm.fixed_k_inference import fixed_k_context
    from sglm.m1.recovery import member_coordinates
    torch.manual_seed(12);model=FrozenRecoveryMatcher(load_t02_config(),'B')
    o=torch.rand(1,3,256,256);s=torch.rand(1,1,256,256);mask=torch.ones(1,256,256,dtype=torch.bool)
    bindings=(ImageBinding(('x',),'optical','native',image_content_hashes(o)),ImageBinding(('x',),'sar','native',image_content_hashes(s)))
    before={k:v.clone() for k,v in model.state_dict().items()}
    with torch.inference_mode():
        normal=model(o,s,mask,mask,image_bindings=bindings,trace=True)
        with fixed_k_context('normal_B_capture') as audit:observed=model(o,s,mask,mask,image_bindings=bindings,trace=True)
        with fixed_k_context('fixed_k') as run:new=model(o,s,mask,mask,image_bindings=bindings,trace=True)
    for key in ['source','target','score','source_member_ids','target_member_ids']:
        assert torch.equal(normal[key],observed[key])
    assert run['solution'].cardinality==audit['K']==normal['counts']['enter_refinement']
    local=new['all_refinement_inputs_and_outputs']
    assert torch.equal(local['source'],member_coordinates(run['packs'][0].representation.original_feature_reference,local['source_member_ids']))
    mapping={(r['source'],r['target']):r for r in run['edges']}
    for u,v,score,association in zip(local['source_member_ids'].tolist(),local['target_member_ids'].tolist(),local['member_scores'].tolist(),local['association_ids'].tolist()):
        assert mapping[(u,v)]['score']==score and mapping[(u,v)]['association']==association
    assert all(torch.equal(value,model.state_dict()[k]) for k,value in before.items())

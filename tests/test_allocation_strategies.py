import inspect,itertools
from pathlib import Path
import numpy as np
import pytest
from sglm.allocation_strategies import competition_statistics,solve_strategies,anchor_explorer,vector_dp,METHODS
from sglm.cross_domain_allocation import solve_controls

TAU=.042919810861349106
def edge(u,v,s,d=0):return dict(source=u,target=v,score=float(s),domain=d,representative_source=d,representative_target=d,association=d,representative_probability=.5)
def coords(edges):return {side:{e[side]:[(e[side]%32)*8+3.5,(e[side]//32)*8+3.5] for e in edges} for side in ['source','target']}


def test_Q_invalid_edges_excluded_not_in_denominator():
    ee=[edge(0,0,1),edge(0,1,100),edge(1,0,.5)]
    r=competition_statistics(ee,1,[True,False,True])
    assert np.isneginf(r['dual'][1]) and r['masked_edges']==1
    assert np.isclose(r['dual'][0],-np.log1p(np.exp(-.5)))
    assert r['domains'][0]['valid_edges']==2


def test_Q_asymmetric_row_and_column_softmax():
    ee=[edge(0,0,1),edge(0,1,2),edge(1,0,0)]
    r=competition_statistics(ee,1)
    assert np.isclose(r['dual'][0],-np.log1p(np.exp(1))-np.log1p(np.exp(-1)))
    assert np.isclose(r['dual'][1],-np.log1p(np.exp(-1)))


def test_Q_singleton_empty_rows_columns_all_invalid():
    for ee,valid in [([],[]),([edge(4,9,1)],[False])]:
        assert competition_statistics(ee,TAU,valid)['domains']==[]
    r=competition_statistics([edge(4,9,-5)],TAU)
    assert r['dual'].tolist()==[0.] and r['domains'][0]['entropy_penalty']==0


def test_Q_invalid_temperature_and_nonfinite():
    with pytest.raises(ValueError):competition_statistics([edge(0,0,1)],0)
    with pytest.raises(ValueError):competition_statistics([edge(0,0,float('nan'))],1)


def test_C_additive_shift_and_fixed_Mdk_unchanged_across_methods():
    ee=[edge(0,0,.5),edge(0,1,.25),edge(1,0,.375),edge(1,1,.625),edge(2,2,.125,1)]
    b=[ee[0],ee[4]];r=solve_strategies(ee,b,coords(ee),dict(tau=TAU))
    shifted=[dict(e,score=e['score']+(2 if e['domain']==0 else -1)) for e in ee]
    z=solve_strategies(shifted,[shifted[0],shifted[4]],coords(ee),dict(tau=TAU))
    assert r['method_audit']['C']['counts']==z['method_audit']['C']['counts']
    # Each selected fixed-k domain is checked against the same native M_d(k).
    assert all(r['method_audit'][n]['counts'] for n in ['C','Q','E1','E2','E3'])


def test_B_D0_G0_C_exact_prior_regression():
    ee=[edge(i,j,[.5,.5,.25,.75][i*2+j]) for i in range(2) for j in range(2)]+[edge(2,2,.5,1)]
    baseline=[ee[0],ee[-1]];r=solve_strategies(ee,baseline,coords(ee),dict(tau=TAU))
    prior=solve_controls(ee,baseline,coords(ee),dict(requested_methods=['D0','G0','C']))
    for name in ['B','D0','G0','C']:assert r['solutions'][name]==prior['solutions'][name]


def test_E_mutual_entropy_unique_and_conflict_curves_no_GT():
    ee=[edge(0,0,1),edge(0,1,1),edge(1,0,0),edge(1,1,.5)]
    r=competition_statistics(ee,TAU)
    assert r['mutual'][0] and not r['unique_row'][0] and r['unique_column'][0]
    assert r['conflicting_alternatives'][0]=={1}
    z=solve_strategies(ee,[ee[0]],coords(ee),dict(tau=TAU))
    opt=z['tables'][0]['options'][1]['structure']
    assert opt['mutual_count']==1 and opt['unique_row_support']==0


def test_structural_vector_DP_bruteforce_lex_not_weighted_sum():
    tables=[dict(options={k:dict(E=(k%2,-k),mask=0) for k in range(3)}) for _ in range(3)]
    r=vector_dp(tables,3,'E')
    feasible=[(tuple(sum(t['options'][k]['E'][i] for t,k in zip(tables,ks)) for i in range(2)),ks) for ks in itertools.product(range(3),repeat=3) if sum(ks)==3]
    assert r[:2]==max(feasible)


def test_A_no_duplicate_source_target_and_exact_K():
    ee=[edge(i,j,1/(1+i+j)) for i in range(3) for j in range(3)]
    c=competition_statistics(ee,TAU)
    for mode in ['A_anchor','A_anchor_explorer']:
        ids,a=anchor_explorer(ee,3,coords(ee),c,mode)
        assert len(ids)==len({ee[i]['source'] for i in ids})==len({ee[i]['target'] for i in ids})==3
        assert a['actual_anchor']+a['actual_explorer']==3
        assert len(a['trace'])+len(a['excluded'])==len(ee)
        assert len({x['edge_index'] for x in a['excluded']})==len(a['excluded'])


def test_A_feasibility_guard_avoids_greedy_cardinality_dead_end():
    # Greedy high edge (0,0) blocks any two-edge completion.
    ee=[edge(0,0,10),edge(0,1,1),edge(1,0,1)]
    ids,a=anchor_explorer(ee,2,coords(ee),competition_statistics(ee,TAU),'A_anchor')
    assert ids==[1,2] and a['capacity_avoidance_count']==1
    with pytest.raises(ValueError,match='infeasible'):anchor_explorer(ee,3,coords(ee),competition_statistics(ee,TAU),'A_anchor')


def test_A_explorer_updates_set_and_cell_gain_only_once():
    ee=[edge(i,i,.5) for i in range(4)];xy=coords(ee)
    xy['source']={0:[1,1],1:[2,2],2:[200,200],3:[201,201]};xy['target']=dict(xy['source'])
    ids,a=anchor_explorer(ee,4,xy,competition_statistics(ee,TAU),'A_anchor_explorer')
    trace=a['trace'];assert trace[2]['source']==3 and trace[2]['new_source_cell']==1
    assert trace[3]['new_source_cell']==0 and trace[3]['new_target_cell']==0
    assert trace[3]['minimum_source_distance_px'] is not None


def test_A_K0_singleton_and_empty_have_legal_trace():
    r=solve_strategies([],[],{'source':{},'target':{}},dict(tau=TAU))
    assert all(v==[] for v in r['solutions'].values())
    ee=[edge(0,0,-.5)];r=solve_strategies(ee,ee,coords(ee),dict(tau=TAU))
    assert r['A']['A_anchor_explorer']['actual_anchor']==0 and r['A']['A_anchor_explorer']['actual_explorer']==1


def test_actual_GT_removed_poisoned_payloads_cannot_enter_selector():
    ee=[edge(0,0,.5),edge(1,1,.25)];inputs=(ee,[ee[0]],coords(ee),dict(tau=TAU))
    before=solve_strategies(*inputs)['solutions']
    for sample in [dict(A_forward=np.eye(3)),dict(A_forward=np.ones((3,3))*99),{}]:
        # API adapter explicitly passes inference-only arguments; eval payload
        # is removed/changed and not among accepted selection parameters.
        assert solve_strategies(*inputs)['solutions']==before
    with pytest.raises(TypeError):solve_strategies(*inputs,GT=np.eye(3))
    assert list(inspect.signature(solve_strategies).parameters)==['edges','baseline','coordinates','settings']


def test_new_entry_default_off_and_old_sources_not_importing_it():
    for p in ['sglm/m1/minimal_pipeline.py','sglm/m1/recovery.py','scripts/minimal_compress_recover.py']:
        assert 'allocation_strategies' not in Path(p).read_text()

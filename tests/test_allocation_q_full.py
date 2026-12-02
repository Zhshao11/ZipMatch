import pytest
from pathlib import Path
from sglm.allocation_q_full import solve_q_full
from sglm.allocation_strategies import solve_strategies


def test_Q_full_is_separate_composite_local_selection_and_keeps_raw_scores():
    matrix=[[10,10,10],[9.9,-10,-10],[-10,-10,9.8]]
    edges=[dict(source=i,target=j,score=s,domain=0,representative_source=0,representative_target=0,association=0) for i,row in enumerate(matrix) for j,s in enumerate(row)]
    xy={side:{i:[i*8+3.5,3.5] for i in range(3)} for side in ['source','target']}
    full=solve_q_full(edges,[edges[0]],xy,dict(tau=1))
    standard=solve_strategies(edges,[edges[0]],xy,dict(tau=1,requested_methods=['Q']))
    assert full['selected_records']!=standard['solutions']['Q']
    assert full['selected_records'][0] in edges and full['raw_scores_preserved']
    assert 'composite' in full['label']


def test_Q_full_empty_and_GT_rejected():
    assert solve_q_full([],[],{'source':{},'target':{}},dict(tau=1))['selected_records']==[]
    with pytest.raises(TypeError):solve_q_full([],[],{'source':{},'target':{}},dict(tau=1),GT={})


def test_Q_full_not_imported_by_main_experiment():
    assert 'allocation_q_full' not in Path('scripts/cross_domain_allocation_strategies.py').read_text()

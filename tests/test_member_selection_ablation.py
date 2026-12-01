import inspect
import numpy as np
from sglm.b_loss_diagnosis import serial_record
from sglm.member_selection_ablation import hungarian_records,coarse_geometry_filter
from sglm.t02.data import load_t02_config


def edge(u,v,score,allowed=True):return serial_record(u,v,0,score,0,0,0,allowed)

def test_hungarian_global_optimum_can_differ_from_mutual():
    rows=hungarian_records([edge(0,0,.9),edge(0,1,.8),edge(1,0,.85),edge(1,1,.1)])
    assert [(r['source'],r['target']) for r in rows]==[(0,1),(1,0)]
    assert sum(r['score'] for r in rows)==1.65


def test_forbidden_edges_no_expansion_and_partial_rejection():
    edges=[edge(0,1,.6),edge(1,1,.8),edge(2,2,-1,False),edge(3,3,1,False)]
    rows=hungarian_records(edges)
    assert [(r['source'],r['target']) for r in rows]==[(1,1)]
    assert hungarian_records([])==[]


def test_rectangular_deterministic_ties_and_shared_budget():
    edges=[edge(u,v,1.) for u in range(3) for v in range(2)]
    first=hungarian_records(edges)
    assert first==hungarian_records(list(reversed(edges)))
    assert len(first)==2 and len({r['source'] for r in first})==len({r['target'] for r in first})==2
    assert len(hungarian_records(edges,p_max=2,f_max=1))==1


def test_hungarian_uses_raw_scores_no_probability_product():
    e=[edge(0,0,.7),edge(0,1,.2),edge(1,0,.3),edge(1,1,.6)]
    assert [(r['source'],r['target']) for r in hungarian_records(e)]==[(0,0),(1,1)]


def test_preliminary_geometry_uses_grid_and_existing_fixed_config():
    cfg=load_t02_config();ids=[0,3,96,99,6,192,198,102]
    rows=[edge(i,i,.8) for i in ids]+[edge(300,400,.9)]
    kept,audit=coarse_geometry_filter(rows,cfg['evaluation'],cfg['seed'])
    assert audit['preliminary_estimation']['success']
    assert {(r['source'],r['target']) for r in kept}=={(i,i) for i in ids}
    assert not audit['GT_used'] and not audit['coordinates_corrected']


def test_geometry_failure_keeps_empty_no_fallback_and_no_GT_signature():
    cfg=load_t02_config();kept,audit=coarse_geometry_filter([edge(0,0,1.)],cfg['evaluation'],cfg['seed'])
    assert kept==[] and audit['preliminary_estimation']['status']=='insufficient_matches'
    kept,audit=coarse_geometry_filter([],cfg['evaluation'],cfg['seed']);assert kept==[]
    assert set(inspect.signature(coarse_geometry_filter).parameters)=={'records','geometry_config','seed'}


def test_hungarian_matches_exhaustive_partial_assignment_objective():
    import itertools
    rng=np.random.default_rng(72)
    for _ in range(20):
        weights=rng.random((3,3));allowed=rng.random((3,3))>.25
        rows=hungarian_records([edge(i,j,float(weights[i,j]),bool(allowed[i,j])) for i in range(3) for j in range(3)])
        best=0.
        for targets in itertools.product([-1,0,1,2],repeat=3):
            actual=[v for v in targets if v>=0]
            if len(actual)!=len(set(actual)):continue
            if any(v>=0 and not allowed[u,v] for u,v in enumerate(targets)):continue
            best=max(best,sum(weights[u,v] for u,v in enumerate(targets) if v>=0))
        assert abs(sum(r['score'] for r in rows)-best)<1e-12

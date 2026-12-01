import itertools
import random
from fractions import Fraction
import numpy as np
import pytest
from sglm.cross_domain_allocation import (build_tables,solve_controls,solve_coverage,
    allocation_dp,occupancy_mask,masks_for_counts)


SETTINGS=dict(time_limit_seconds=60,threads=1,seed=20261125)


def edge(u,v,s,d=0):
    return dict(source=u,target=v,score=float(s),domain=d,representative_source=d,
                representative_target=d,association=d,representative_probability=.5)


def xy(edges,positions=None):
    positions=positions or {}
    return {side:{r[side]:positions.get((side,r[side]),[8*(r[side]%32)+3.5,8*(r[side]//32)+3.5]) for r in edges} for side in ['source','target']}


def test_centering_invariant_domain_additive_constants():
    edges=[edge(0,0,.5,0),edge(1,1,.25,0),edge(2,2,.125,1),edge(3,3,.0625,1)]
    base=[edges[0],edges[2]]
    a=solve_controls(edges,base,xy(edges),SETTINGS)
    shifted=[dict(r,score=r['score']+[4,-2][r['domain']]) for r in edges]
    b=solve_controls(shifted,[shifted[0],shifted[2]],xy(edges),SETTINGS)
    assert a['method_audit']['C']['counts']==b['method_audit']['C']['counts']
    assert Fraction(a['method_audit']['C']['centered_numerator'],a['method_audit']['C']['centered_denominator'])==Fraction(b['method_audit']['C']['centered_numerator'],b['method_audit']['C']['centered_denominator'])


def test_fixed_k_optimal_sets_identical_after_exact_centering():
    # Different candidate counts, negative values, BF16-representable ties, near tie.
    edges=[edge(i,j,s) for (i,j),s in zip(itertools.product(range(2),repeat=2),[.5,.5,-.5,np.nextafter(.5,1.)])]+[edge(2,2,-2,1)]
    data=build_tables(edges,[edges[0]],xy(edges));ordered=sorted(edges,key=lambda r:(r['source'],r['target']))
    for t in data['tables']:
        ee=[r for r in ordered if r['domain']==t['domain'][0]]
        mu=sum(Fraction(r['score']) for r in ee)/len(ee)
        for k in t['options']:
            feasible=[c for c in itertools.combinations(ee,k) if len({r['source'] for r in c})==len({r['target'] for r in c})==k]
            raw=[sum((Fraction(r['score']) for r in c),Fraction()) for c in feasible]
            centered=[v-k*mu for v in raw]
            assert [i for i,v in enumerate(raw) if v==max(raw)]==[i for i,v in enumerate(centered) if v==max(centered)]


def test_empty_zero_single_negative_and_rational_denominator():
    r=solve_controls([],[],{'source':{},'target':{}},SETTINGS)
    assert all(v==[] for v in r['solutions'].values())
    edges=[edge(0,i,-.5-i/8) for i in range(3)]+[edge(1,3,-.25,1)]
    r=solve_controls(edges,[edges[0]],xy(edges),SETTINGS)
    assert len(r['solutions']['C'])==1 and r['mean_lcm']==3
    assert r['H_solver']['primary_proven_optimal']


def test_occupancy_uses_actual_members_not_center_and_counts_unique():
    rows=[edge(0,0,1),edge(1,1,1)]
    coordinates=xy(rows,{('source',0):[1,1],('source',1):[254,254],('target',0):[1,1],('target',1):[2,2]})
    assert occupancy_mask(rows,'source',coordinates).bit_count()==2
    assert occupancy_mask(rows,'target',coordinates).bit_count()==1
    assert occupancy_mask([edge(2,2,1)],'source',{'source':{2:[127.5,127.5]}}).bit_count()==1


def table(options,B=1):
    return dict(B_count=B,options={k:dict(raw=v,source_mask=s,target_mask=t,centered=v,mask=0) for k,(v,s,t) in options.items()})


def test_H_requires_both_sides_and_D0_is_feasible():
    tables=[table({0:(0,0,0),1:(10,1,1),2:(19,3,1)}),
            table({0:(0,0,0),1:(1,2,2)})]
    g=allocation_dp(tables,2,'raw')[1]
    assert g==(2,0)
    counts,a=solve_coverage(tables,2,[1,1],g,SETTINGS)
    assert counts==[1,1] and a['primary_proven_optimal'] and a['returned_D0']
    assert a['exception'] is None


def test_H_nonbinding_matches_G0():
    tables=[table({0:(0,0,0),1:(10,1,1),2:(19,3,3)}),table({0:(0,0,0),1:(1,2,2)})]
    g=allocation_dp(tables,2,'raw')[1];counts,a=solve_coverage(tables,2,[1,1],g,SETTINGS)
    assert counts==list(g) and a['status']=='optimal_G0_feasible'


def test_H_no_alternative_fixed_k_matching_to_gain_coverage():
    # Each k has ONE canonical local option. Do not enumerate alternative equal
    # primary matchings in coverage solver to satisfy missing grid cell.
    tables=[table({0:(0,0,0),1:(10,1,1),2:(19,1,1)}),table({0:(0,0,0),1:(1,2,2)})]
    counts,a=solve_coverage(tables,2,[1,1],[2,0],SETTINGS)
    assert counts==[1,1] and a['primary_proven_optimal']


def test_H_timeout_and_exception_explicit_incumbent(monkeypatch):
    tables=[table({0:(0,0,0),1:(10,1,1),2:(19,1,1)}),table({0:(0,0,0),1:(1,2,2)})]
    counts,a=solve_coverage(tables,2,[1,1],[2,0],dict(SETTINGS,time_limit_seconds=0))
    assert counts==[1,1] and not a['primary_proven_optimal'] and a['initial_objective_unimproved'] and a['status']=='time_limit_D0_incumbent'
    from scipy.optimize._highspy import _core as h
    monkeypatch.setattr(h,'_Highs',lambda: (_ for _ in ()).throw(RuntimeError('simulated')))
    counts,a=solve_coverage(tables,2,[1,1],[2,0],SETTINGS)
    assert counts==[1,1] and a['status']=='solver_exception_feasible_incumbent' and a['exception']['message']=='simulated'


def test_H_exact_brute_random_all_allocations_and_ties():
    rng=random.Random(41)
    for _ in range(12):
        tables=[table({k:(rng.randrange(-8,12),rng.randrange(1,16),rng.randrange(1,16)) for k in range(1,3)}|{0:(0,0,0)}) for d in range(4)]
        d=[1]*4;g=allocation_dp(tables,4,'raw')[1];counts,a=solve_coverage(tables,4,d,g,SETTINGS)
        ref=masks_for_counts(tables,d);valid=[]
        for ks in itertools.product(range(3),repeat=4):
            m=masks_for_counts(tables,ks)
            if sum(ks)==4 and all(x.bit_count()>=y.bit_count() for x,y in zip(m,ref)):
                valid.append((sum(t['options'][k]['raw'] for t,k in zip(tables,ks)),ks))
        assert a['exception'] is None and a['primary_proven_optimal'] and a['canonical_tie_complete']
        assert tuple(counts)==max(valid)[1]


def test_H_numeric_range_safety():
    from sglm.cross_domain_allocation import _safe_integer_coefficients
    with pytest.raises(ValueError,match='range'):_safe_integer_coefficients([table({0:(0,0,0),1:(2**51+1,1,1),2:(1,1,1)})])


def test_shared_members_and_invalid_coordinates_block():
    edges=[edge(0,0,1,0),edge(0,1,1,1)]
    with pytest.raises(ValueError,match='Shared'):solve_controls(edges,[edges[0]],xy(edges),SETTINGS)
    edges=[edge(0,0,1)]
    with pytest.raises(ValueError,match='coordinate'):solve_controls(edges,edges,{'source':{},'target':{}},SETTINGS)


def test_GT_is_not_selection_input_and_raw_records_unchanged():
    import inspect
    assert list(inspect.signature(solve_controls).parameters)==['edges','baseline','coordinates','settings']
    edges=[edge(0,0,.5),edge(1,1,.25),edge(2,2,.125,1)];base=[edges[0],edges[2]]
    expected=None
    for gt in [None,np.eye(3),np.ones((3,3))*999]:
        result=solve_controls(edges,base,xy(edges),SETTINGS)
        current=result['solutions']
        assert expected is None or current==expected
        expected=current
        assert all(r in edges for rows in current.values() for r in rows)


def test_new_module_is_not_imported_in_production():
    from pathlib import Path
    for path in ['sglm/m1/minimal_pipeline.py','sglm/m1/recovery.py','scripts/minimal_compress_recover.py']:
        assert 'cross_domain_allocation' not in Path(path).read_text()


def test_native_worker_isolation_and_timeout_are_explicit(monkeypatch):
    tables=[table({0:(0,0,0),1:(10,1,1),2:(19,1,1)}),table({0:(0,0,0),1:(1,2,2)})]
    settings=dict(SETTINGS,isolate_h_process=True)
    counts,a=solve_coverage(tables,2,[1,1],[2,0],settings)
    assert counts==[1,1] and a['primary_proven_optimal'] and a['worker_isolated']
    import subprocess
    def timeout(*args,**kwargs):raise subprocess.TimeoutExpired('worker',60)
    monkeypatch.setattr(subprocess,'run',timeout)
    counts,a=solve_coverage(tables,2,[1,1],[2,0],settings)
    assert counts==[1,1] and a['status']=='worker_timeout_D0_incumbent' and not a['primary_proven_optimal']


def test_native_worker_crash_retains_D0_without_optimal_claim(monkeypatch):
    from types import SimpleNamespace
    import subprocess
    tables=[table({0:(0,0,0),1:(10,1,1),2:(19,1,1)}),table({0:(0,0,0),1:(1,2,2)})]
    monkeypatch.setattr(subprocess,'run',lambda *args,**kwargs:SimpleNamespace(returncode=-6,stderr='native crash'))
    counts,a=solve_coverage(tables,2,[1,1],[2,0],dict(SETTINGS,isolate_h_process=True))
    assert counts==[1,1] and a['status']=='worker_exception_D0_incumbent' and not a['primary_proven_optimal']

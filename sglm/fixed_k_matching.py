"""Exact fixed-cardinality partial bipartite matching, GT-free, no new scoring.

Main solver: actual connected components (<=4 vertices on either side), exhaustive
local cardinality frontier, then global cardinality DP. Original IEEE floats are
encoded exactly as integers over one power-of-two denominator, NOT quantized.
"""
from collections import defaultdict
from dataclasses import dataclass
import math
import time


class InfeasibleMatching(ValueError):pass
class UnsupportedComponent(ValueError):pass


@dataclass
class FixedKResult:
    selected_records:list
    cardinality:int
    objective:float
    objective_numerator:int
    denominator_exponent:int
    component_audit:list
    solve_seconds:float
    capacity:int|None
    status:str='optimal'


def canonical_key(r):
    return (r['source'],r['target'],r.get('representative_source',-1),r.get('representative_target',-1),r.get('association',-1))


def _validate(edges,K):
    if type(K) is not int or K<0:raise ValueError('K must be a nonnegative Python integer')
    seen=set()
    for r in edges:
        if any(type(r[k]) is not int or r[k]<0 for k in ['source','target']):raise ValueError('Member IDs must be nonnegative integers')
        if not math.isfinite(float(r['score'])):raise ValueError('Nonfinite edge score')
        pair=(r['source'],r['target'])
        if pair in seen:raise ValueError('Duplicate member edge')
        seen.add(pair)


def exact_score_weights(edges):
    ratios=[float(r['score']).as_integer_ratio() for r in edges]
    exponents=[den.bit_length()-1 for _,den in ratios]
    exponent=max(exponents,default=0)
    weights=[num<<(exponent-power) for (num,_),power in zip(ratios,exponents)]
    return weights,exponent


def objective_numerator(records,exponent):
    value=0
    for r in records:
        num,den=float(r['score']).as_integer_ratio();power=den.bit_length()-1
        if power>exponent:raise ValueError('Objective denominator too coarse')
        value+=num<<(exponent-power)
    return value


def connected_components(edges):
    adjacency=defaultdict(list)
    for i,r in enumerate(edges):
        adjacency[(0,r['source'])].append(i);adjacency[(1,r['target'])].append(i)
    visited=set();components=[]
    for start in sorted(adjacency):
        if start in visited:continue
        stack=[start];visited.add(start);edge_ids=set();source=set();target=set()
        while stack:
            vertex=stack.pop();(source if vertex[0]==0 else target).add(vertex[1])
            for i in adjacency[vertex]:
                edge_ids.add(i);r=edges[i]
                neighbor=(1,r['target']) if vertex[0]==0 else (0,r['source'])
                if neighbor not in visited:visited.add(neighbor);stack.append(neighbor)
        components.append((sorted(source),sorted(target),tuple(sorted(edge_ids))))
    return components


def _local_frontier(edges,weights,source,target,ids):
    if len(source)>4 or len(target)>4:
        raise UnsupportedComponent(f'Actual connected component exceeds certified 4x4: {len(source)}x{len(target)}')
    target_bit={v:1<<i for i,v in enumerate(target)};choices=defaultdict(list)
    for i in ids:choices[edges[i]['source']].append(i)
    best={}
    def visit(row,used,value,picked):
        if row==len(source):
            key=len(picked);candidate=(value,tuple(sorted(picked)));old=best.get(key)
            if old is None or candidate[0]>old[0] or (candidate[0]==old[0] and candidate[1]<old[1]):best[key]=candidate
            return
        visit(row+1,used,value,picked)
        for i in choices[source[row]]:
            bit=target_bit[edges[i]['target']]
            if not used&bit:visit(row+1,used|bit,value+weights[i],picked+(i,))
    visit(0,0,0,())
    return best


def solve_fixed_k(edges,K):
    """Return exactly K original records, sorted as B's final source/target order.

    No GT, coordinates, score normalizer, thresholds or per-domain quota inputs.
    Duplicates/nonfinite/invalid IDs are errors. Absent edges are never invented.
    Equal objective -> deterministic lexicographically smallest canonical edge set.
    """
    begin=time.perf_counter();_validate(edges,K)
    ordered=sorted(edges,key=canonical_key);weights,exponent=exact_score_weights(ordered)
    if K==0:return FixedKResult([],0,0.,0,exponent,[],time.perf_counter()-begin,None)
    components=connected_components(ordered);frontiers=[];capacity=0
    for source,target,ids in components:
        frontier=_local_frontier(ordered,weights,source,target,ids);frontiers.append(frontier);capacity+=max(frontier)
    if K>capacity:raise InfeasibleMatching(f'K={K} exceeds exact matching capacity={capacity}')
    # At fixed cardinality, lexicographically earlier canonical edge sets have
    # larger bitmasks when earlier edge IDs occupy more significant bits.
    # Exact integer bitsets avoid copying long selected-edge tuples in the DP.
    bit_for=lambda i:1<<(len(ordered)-1-i)
    dp=[None]*(K+1);dp[0]=(0,0)
    for frontier in frontiers:
        options=[(k,value,sum(bit_for(i) for i in ids)) for k,(value,ids) in sorted(frontier.items())]
        new=[None]*(K+1)
        for previous,state in enumerate(dp):
            if state is None:continue
            for k,local_value,local_mask in options:
                total=previous+k
                if total>K:continue
                value=state[0]+local_value;old=new[total]
                if old is None or value>=old[0]:
                    mask=state[1]|local_mask
                    if old is None or value>old[0] or mask>old[1]:new[total]=(value,mask)
        dp=new
    optimum=dp[K]
    if optimum is None:raise InfeasibleMatching(f'No feasible exact K={K} solution')
    chosen={i for i in range(len(ordered)) if optimum[1]&bit_for(i)};audit=[]
    for (source,target,ids),frontier in zip(components,frontiers):
        k=sum(i in chosen for i in ids)
        audit.append(dict(source_ids=source,target_ids=target,edge_count=len(ids),capacity=max(frontier),selected_cardinality=k,
                          cardinality_frontier_numerators={str(n):v for n,(v,_) in sorted(frontier.items())},
                          support_domains=sorted({(ordered[i].get('representative_source',-1),ordered[i].get('representative_target',-1)) for i in ids})))
    records=[ordered[i] for i in sorted(chosen)]
    assert len(records)==K and len({r['source'] for r in records})==len({r['target'] for r in records})==K
    return FixedKResult(records,K,math.fsum(float(r['score']) for r in records),optimum[0],exponent,audit,time.perf_counter()-begin,capacity)

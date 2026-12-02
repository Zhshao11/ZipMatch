"""Opt-in Q/E fixed-frontier allocation and A set selection; no GT/backend API."""
from collections import defaultdict,Counter
from fractions import Fraction
from functools import lru_cache
import math,time
import numpy as np
from scipy.special import logsumexp
from .cross_domain_allocation import build_tables,allocation_dp,occupancy_mask
from .member_score_diagnosis import require,domain_key
from .fixed_k_matching import exact_score_weights,objective_numerator

METHODS=['B','D0','G0','C','Q','E1','E2','E3','A_anchor','A_anchor_explorer']


def competition_statistics(edges,tau,valid=None):
    """Sparse valid-edge row/column softmax; absent or masked edges excluded.

    No empty row/column contributes entropy. Singleton normalized entropy=0.
    Derived logarithms use CPU binary64, NOT recomputed original descriptors.
    """
    require(math.isfinite(tau) and tau>0,'Q needs a fixed positive temperature')
    if valid is None:valid=[True]*len(edges)
    require(len(valid)==len(edges),'Validity length mismatch')
    rows=defaultdict(list);cols=defaultdict(list);domains=defaultdict(list)
    for i,(r,v) in enumerate(zip(edges,valid)):
        if not v:continue
        require(math.isfinite(r['score']),'Nonfinite valid score')
        d=domain_key(r);rows[(d,r['source'])].append(i);cols[(d,r['target'])].append(i);domains[d].append(i)
    qr=np.full(len(edges),-np.inf);qc=qr.copy();row_best={};col_best={};row_unique={};col_unique={};row_H=defaultdict(list);col_H=defaultdict(list)
    for groups,values,best,unique,H in [(rows,qr,row_best,row_unique,row_H),(cols,qc,col_best,col_unique,col_H)]:
        for (d,endpoint),ids in sorted(groups.items()):
            logits=np.array([edges[i]['score']/tau for i in ids],dtype=np.float64);logs=logits-logsumexp(logits)
            for i,z in zip(ids,logs):values[i]=z
            probs=np.exp(logs);entropy=float(-np.sum(probs*logs));norm=entropy/math.log(len(ids)) if len(ids)>1 else 0.
            H[d].append((entropy,norm))
            # Source/target ID order is the original argmax tie convention.
            tied=[i for i in ids if edges[i]['score']==max(edges[j]['score'] for j in ids)]
            which=min(tied,key=lambda i:(edges[i]['source'],edges[i]['target']))
            best[(d,endpoint)]=which;unique[(d,endpoint)]=len(tied)==1
    dual=qr+qc;mutual={};unique_row={};unique_col={};conflicts={}
    for d,ids in domains.items():
        for i in ids:
            r=edges[i];row=(d,r['source']);col=(d,r['target'])
            mutual[i]=row_best[row]==i and col_best[col]==i
            unique_row[i]=row_best[row]==i and row_unique[row]
            unique_col[i]=col_best[col]==i and col_unique[col]
            alternatives=set(rows[row]+cols[col])-{i}
            conflicts[i]=set(j for j in alternatives if edges[j]['score']>=r['score'])
    summaries=[]
    for d,ids in sorted(domains.items()):
        rh=row_H[d];ch=col_H[d]
        summaries.append(dict(domain=d,valid_edges=len(ids),row_count=len(rh),column_count=len(ch),
            row_entropy_mean=math.fsum(x[0] for x in rh)/len(rh),column_entropy_mean=math.fsum(x[0] for x in ch)/len(ch),
            row_normalized_entropy=math.fsum(x[1] for x in rh)/len(rh),column_normalized_entropy=math.fsum(x[1] for x in ch)/len(ch),
            entropy_penalty=(math.fsum(x[1] for x in rh)/len(rh)+math.fsum(x[1] for x in ch)/len(ch))/2,
            dual_min=float(min(dual[i] for i in ids)),dual_max=float(max(dual[i] for i in ids)),mutual_edges=sum(mutual[i] for i in ids)))
    return dict(dual=dual,mutual=mutual,unique_row=unique_row,unique_column=unique_col,conflicting_alternatives=conflicts,domains=summaries,
                valid_indices=[i for i,v in enumerate(valid) if v],masked_edges=sum(not v for v in valid))


def vector_dp(tables,K,field):
    """Exact lexicographic additive structural objective; no weighted sum."""
    sample=next((o[field] for t in tables for o in t['options'].values()),(0,0) if field=='E2' else (0,0,0))
    dp={0:((0,)*len(sample),(),0)}
    for t in tables:
        new={}
        for total,(value,counts,mask) in sorted(dp.items()):
            for k,o in sorted(t['options'].items()):
                if total+k>K:continue
                candidate=(tuple(a+b for a,b in zip(value,o[field])),counts+(k,),mask|o['mask'])
                if total+k not in new or candidate[:2]>new[total+k][:2]:new[total+k]=candidate
        dp=new
    require(K in dp,'Structural fixed K infeasible')
    return dp[K]


def _rows(mask,ordered):return [r for i,r in enumerate(ordered) if mask & (1<<(len(ordered)-1-i))]
def _indices(mask,N):return [i for i in range(N) if mask & (1<<(N-1-i))]
def _cell(xy):
    x,y=[max(0,min(3,int(v/255*4))) for v in xy]
    return 4*y+x


def anchor_explorer(ordered,K,coordinates,competition,mode):
    """Feasibility-preserving greedy SET control, not a global-optimal DP.

    Every accepted edge must leave enough residual one-to-one capacity for K.
    Native fixed S2 domain independence was checked by build_tables/prepare.
    """
    require(mode in ['A_anchor','A_anchor_explorer'] and type(K) is int and K>=0,'Invalid A mode/K')
    begin=time.perf_counter();N=len(ordered);domains=sorted({domain_key(r) for r in ordered});d_index={d:i for i,d in enumerate(domains)}
    sources={d:sorted({r['source'] for r in ordered if domain_key(r)==d}) for d in domains}
    targets={d:sorted({r['target'] for r in ordered if domain_key(r)==d}) for d in domains}
    d_ids=[d_index[domain_key(r)] for r in ordered]
    src_bit=[];tgt_bit=[];adj=[]
    for d in domains:
        adj.append([[targets[d].index(r['target']) for r in ordered if domain_key(r)==d and r['source']==u] for u in sources[d]])
    for r in ordered:
        d=domain_key(r);src_bit.append(1<<sources[d].index(r['source']));tgt_bit.append(1<<targets[d].index(r['target']))
    @lru_cache(None)
    def capacity(d,blocked_source,blocked_target):
        @lru_cache(None)
        def walk(row,used):
            if row==len(adj[d]):return 0
            best=walk(row+1,used)
            if not blocked_source&(1<<row):
                for v in adj[d][row]:
                    if not (used|blocked_target)&(1<<v):best=max(best,1+walk(row+1,used|(1<<v)))
            return best
        return walk(0,0)
    blocked_s=[0]*len(domains);blocked_t=blocked_s.copy();caps=[capacity(d,0,0) for d in range(len(domains))]
    require(sum(caps)>=K,'A infeasible K: no legal fixed-K completion; no silent K reduction')
    anchor_keys=[(int(competition['mutual'][i]),float(competition['dual'][i]),r['score'],r.get('representative_probability',0.),-r['source'],-r['target']) for i,r in enumerate(ordered)]
    anchor_order=sorted(range(N),key=lambda i:anchor_keys[i],reverse=True)
    xy_s=np.asarray([coordinates['source'][r['source']] for r in ordered],float).reshape(-1,2);xy_t=np.asarray([coordinates['target'][r['target']] for r in ordered],float).reshape(-1,2)
    cells_s=[_cell(x) for x in xy_s];cells_t=[_cell(x) for x in xy_t]
    available=set(range(N));selected=[];trace=[];excluded=[];domain_used=Counter();occupied_s=set();occupied_t=set();min_s=np.full(N,np.inf);min_t=min_s.copy();reasons=Counter();fallbacks=[]
    anchor_budget=K if mode=='A_anchor' else K//2
    total_capacity=sum(caps)
    def can_take(i):
        d=d_ids[i];new=capacity(d,blocked_s[d]|src_bit[i],blocked_t[d]|tgt_bit[i])
        return total_capacity-caps[d]+new>=K-len(selected)-1,new
    while len(selected)<K:
        phase='Anchor' if len(selected)<anchor_budget else 'Explorer'
        conflicts=[i for i in sorted(available) if blocked_s[d_ids[i]]&src_bit[i] or blocked_t[d_ids[i]]&tgt_bit[i]]
        for i in conflicts:
            available.remove(i);reasons['endpoint_conflict']+=1;excluded.append(dict(edge_index=i,step=len(selected),reason='endpoint_conflict'))
        if phase=='Anchor':candidates=[i for i in anchor_order if i in available]
        else:
            def explorer_key(i):
                ns=int(cells_s[i] not in occupied_s);nt=int(cells_t[i] not in occupied_t)
                ds=0. if not selected else float(min_s[i]);dt=0. if not selected else float(min_t[i])
                return (ns+nt,min(ns,nt),min(ds,dt),int(domain_used[d_ids[i]]==0),-domain_used[d_ids[i]],*anchor_keys[i])
            candidates=sorted(available,key=explorer_key,reverse=True)
        chosen=None;residual=None
        for i in candidates:
            ok,new=can_take(i)
            if ok:chosen=i;residual=new;break
            # An edge not in any K-completion of current S can never become
            # feasible after extending S. It is permanently excluded, not forced.
            available.remove(i);reasons['would_block_fixed_K']+=1;excluded.append(dict(edge_index=i,step=len(selected),reason='would_block_fixed_K'))
        if chosen is None:
            raise ValueError('A has no legal completion after feasibility guard; no baseline substitution')
        i=chosen;r=ordered[i];d=d_ids[i];ns=int(cells_s[i] not in occupied_s);nt=int(cells_t[i] not in occupied_t)
        before_raw=max((ordered[j]['score'] for j in available),default=r['score']);ds=None if not selected else math.sqrt(float(min_s[i]));dt=None if not selected else math.sqrt(float(min_t[i]))
        trace.append(dict(step=len(selected),phase=phase,edge_index=i,source=r['source'],target=r['target'],domain=domains[d],raw_score=r['score'],
                          anchor_key=list(anchor_keys[i]),new_source_cell=ns,new_target_cell=nt,source_cell=cells_s[i],target_cell=cells_t[i],
                          minimum_source_distance_px=ds,minimum_target_distance_px=dt,domain_previous_count=domain_used[d],
                          loss_vs_highest_remaining_raw=before_raw-r['score'],remaining_capacity_after=total_capacity-caps[d]+residual))
        selected.append(i);available.remove(i);blocked_s[d]|=src_bit[i];blocked_t[d]|=tgt_bit[i];total_capacity+=residual-caps[d];caps[d]=residual;domain_used[d]+=1;occupied_s.add(cells_s[i]);occupied_t.add(cells_t[i])
        min_s=np.minimum(min_s,np.square(xy_s-xy_s[i]).sum(1));min_t=np.minimum(min_t,np.square(xy_t-xy_t[i]).sum(1))
    final_compatible=0
    for i in sorted(available):
        reason='final_endpoint_conflict' if (blocked_s[d_ids[i]]&src_bit[i] or blocked_t[d_ids[i]]&tgt_bit[i]) else 'budget_full'
        final_compatible+=reason=='budget_full';reasons[reason]+=1
        excluded.append(dict(edge_index=i,step=len(selected),reason=reason))
    require(len(selected)+len(excluded)==N and len({x['edge_index'] for x in excluded})==len(excluded),'A candidate reason partition incomplete')
    counts=Counter(t['phase'] for t in trace)
    return sorted(selected),dict(kind='set-level feasibility-preserving greedy; not pure domain reweighting or global optimum',status='complete',
        anchor_budget=anchor_budget,explorer_budget=K-anchor_budget,actual_anchor=counts['Anchor'],actual_explorer=counts['Explorer'],
        trace=trace,excluded=excluded,excluded_reason_counts=dict(reasons),unselected_without_conflict=final_compatible,fallbacks=fallbacks,
        capacity_avoidance_count=reasons['would_block_fixed_K'],conflict_backtracking=False,wall_seconds=time.perf_counter()-begin)


def solve_strategies(edges,baseline,coordinates,settings):
    start=time.perf_counter();data=build_tables(edges,baseline,coordinates);ordered=data['ordered'];tables=data['tables'];N=len(ordered);K=data['K'];exp=data['exponent']
    requested=settings.get('requested_methods',METHODS[1:]);require(requested and set(requested)<=set(METHODS[1:]),'Unknown explicit strategy')
    t=time.perf_counter();comp=competition_statistics(ordered,settings['tau']);summaries={tuple(r['domain']):r for r in comp['domains']}
    qweights,qexp=exact_score_weights([dict(score=float(q)) for q in comp['dual']])
    entropy_weights,hexp=exact_score_weights([dict(score=-summaries[t['domain']]['entropy_penalty']) for t in tables])
    for di,table in enumerate(tables):
        for k,o in table['options'].items():
            ids=_indices(o['mask'],N);mutual=sum(comp['mutual'][i] for i in ids);ur=sum(comp['unique_row'][i] for i in ids);uc=sum(comp['unique_column'][i] for i in ids);conflict=len(set().union(*(comp['conflicting_alternatives'][i] for i in ids)) if ids else set())
            o.update(Q=sum(qweights[i] for i in ids),E1=k*entropy_weights[di],E2=(mutual,mutual*(12//k) if k else 0),
                     E3=(ur+uc,mutual,-conflict),structure=dict(unique_row_support=ur,unique_column_support=uc,mutual_count=mutual,mutual_fraction=mutual/k if k else 0.,conflicting_alternatives=conflict))
    feature_seconds=time.perf_counter()-t;solutions={'B':sorted(baseline,key=lambda r:(r['source'],r['target']))};solver={};A={}
    for name in requested:
        t=time.perf_counter()
        if name=='D0':
            counts=tuple(x['B_count'] for x in tables);mask=0
            for table,k in zip(tables,counts):mask|=table['options'][k]['mask']
            objective=sum(table['options'][k]['raw'] for table,k in zip(tables,counts))
        elif name in ['G0','C','Q','E1']:
            field={'G0':'raw','C':'centered'}.get(name,name);objective,counts,mask=allocation_dp(tables,K,field)
        elif name in ['E2','E3']:objective,counts,mask=vector_dp(tables,K,name)
        else:
            ids,A[name]=anchor_explorer(ordered,K,coordinates,comp,name);mask=sum(1<<(N-1-i) for i in ids);counts=None;objective=None
        solutions[name]=_rows(mask,ordered)
        solver[name]=dict(status='deterministic_greedy_complete' if name.startswith('A_') else 'optimal_for_exact_encoded_objective',seconds=time.perf_counter()-t,
                          allocation_counts=list(counts) if counts is not None else None,objective=objective)
    audit={};emap={(r['source'],r['target']):r for r in ordered};index={(r['source'],r['target']):i for i,r in enumerate(ordered)}
    for name,rows in solutions.items():
        require(len(rows)==K and len({r['source'] for r in rows})==len({r['target'] for r in rows})==K,'Fixed K / one-to-one violated: '+name)
        require(all(emap.get((r['source'],r['target']))==r for r in rows),'Original edge/score/provenance differs')
        counts=[];cent=Fraction();q=0;e1=0;e2=(Fraction(),Fraction());e3=(0,0,0)
        for table in tables:
            actual=[r for r in rows if domain_key(r)==table['domain']];k=len(actual);counts.append(k);o=table['options'][k]
            if name not in ['B','A_anchor','A_anchor_explorer']:require(actual==_rows(o['mask'],ordered),'Fixed k differs from common M_d(k)')
            cent+=Fraction(objective_numerator(actual,exp))-Fraction(k*table['score_sum_integer'],table['edge_count'])
            ids=[index[(r['source'],r['target'])] for r in actual];q+=sum(qweights[i] for i in ids);e1+=k*entropy_weights[len(counts)-1]
            mutual=sum(comp['mutual'][i] for i in ids);e2=tuple(a+b for a,b in zip(e2,(Fraction(mutual),Fraction(mutual,k) if k else Fraction())))
            part=(sum(comp['unique_row'][i]+comp['unique_column'][i] for i in ids),mutual,-len(set().union(*(comp['conflicting_alternatives'][i] for i in ids)) if ids else set()));e3=tuple(a+b for a,b in zip(e3,part))
        sm=occupancy_mask(rows,'source',coordinates);tm=occupancy_mask(rows,'target',coordinates)
        audit[name]=dict(counts=counts,raw_numerator=objective_numerator(rows,exp),centered_numerator=cent.numerator,centered_denominator=cent.denominator*(1<<exp),Q_numerator=q,Q_exponent=qexp,E1_numerator=e1,E1_exponent=hexp,
                         E2_objective=[str(x) for x in e2],E3_objective=e3,source_occupied=sm.bit_count(),target_occupied=tm.bit_count(),active_domains=sum(k>0 for k in counts),emptied_vs_B=sum(k==0 and table['B_count']>0 for table,k in zip(tables,counts)))
    data.pop('ordered')
    for table in tables:
        table['competition']=summaries[table['domain']]
        for o in table['options'].values():
            o.pop('mask');o['E2']=[str(x) for x in o['E2']]
    for row in solver.values():
        if isinstance(row['objective'],tuple):row['objective']=[str(x) for x in row['objective']]
    data.update(solutions=solutions,method_audit=audit,solver=solver,A=A,tau=settings['tau'],Q_exponent=qexp,E1_exponent=hexp,
                competition_table_seconds=feature_seconds,total_selection_seconds=time.perf_counter()-start,E2_ratio_integer_denominator=12,GT_used=False,
                objective_semantics='Q/E1 exact sums of recorded binary64 derived values; not exact real-log arithmetic; E2 exact ratio sum encoded with denominator12; E3 integer lex tuple')
    return data

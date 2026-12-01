"""GT-free exact score/tie diagnostics: D, D_keep, G and G_keep.

Domain independence is checked from actual member endpoints, not inferred from
component labels. Primary scores use the old lossless binary rational encoding.
Only a capped count of global optima is retained, never exponential solution sets.
"""
from collections import defaultdict,Counter
import math
import time
from .fixed_k_matching import canonical_key,exact_score_weights,objective_numerator


def require(condition,message):
    if not condition:raise ValueError(message)


def domain_key(r):return (r['representative_source'],r['representative_target'])


def prepare(edges,baseline):
    ordered=sorted(edges,key=canonical_key);pairs={};groups=defaultdict(list);source_owner={};target_owner={};labels={}
    for i,r in enumerate(ordered):
        require(type(r['source']) is int and type(r['target']) is int and r['source']>=0 and r['target']>=0,'Illegal member ID')
        require(math.isfinite(float(r['score'])),'Nonfinite original score')
        pair=(r['source'],r['target']);d=domain_key(r)
        require(pair not in pairs,'Duplicate edge / ambiguous domain provenance')
        require(type(d[0]) is int and type(d[1]) is int,'Invalid domain ID')
        require(r['source'] not in source_owner or source_owner[r['source']]==d,'Shared source across domains: joint constrained solver required')
        require(r['target'] not in target_owner or target_owner[r['target']]==d,'Shared target across domains: joint constrained solver required')
        source_owner[r['source']]=d;target_owner[r['target']]=d
        if 'domain' in r:
            require(r['domain'] not in labels or labels[r['domain']]==d,'Domain index maps to multiple support pairs');labels[r['domain']]=d
        pairs[pair]=i;groups[d].append(i)
    source=set();target=set();baseline_ids=set();baseline_by_domain=Counter()
    for r in baseline:
        pair=(r['source'],r['target']);require(pair in pairs,'B edge absent from E')
        original=ordered[pairs[pair]]
        require(original['score']==r['score'] and domain_key(original)==domain_key(r),'B score or provenance differs from E')
        require(r['source'] not in source and r['target'] not in target,'B is not one-to-one')
        source.add(r['source']);target.add(r['target']);baseline_ids.add(pairs[pair]);baseline_by_domain[domain_key(r)]+=1
    weights,exponent=exact_score_weights(ordered)
    return ordered,groups,weights,exponent,baseline_ids,baseline_by_domain


def frontier_for_domain(ordered,ids,weights,baseline_ids,edge_count):
    source=sorted({ordered[i]['source'] for i in ids});target=sorted({ordered[i]['target'] for i in ids})
    require(len(source)<=4 and len(target)<=4,'Domain exceeds certified 4x4 exact enumeration')
    choices=defaultdict(list);bits={v:1<<j for j,v in enumerate(target)}
    for i in ids:choices[ordered[i]['source']].append(i)
    front={}
    def visit(row,used,value,mask,count,overlap):
        if row==len(source):
            old=front.get(count)
            if old is None or value>old['value']:
                front[count]=dict(value=value,mask=mask,keep=overlap,keep_mask=mask,primary_count=1,keep_count=1)
            elif value==old['value']:
                old['primary_count']+=1;old['mask']=max(old['mask'],mask)
                if overlap>old['keep']:old.update(keep=overlap,keep_mask=mask,keep_count=1)
                elif overlap==old['keep']:old['keep_count']+=1;old['keep_mask']=max(old['keep_mask'],mask)
            return
        visit(row+1,used,value,mask,count,overlap)
        for i in choices[source[row]]:
            bit=bits[ordered[i]['target']]
            if not used&bit:visit(row+1,used|bit,value+weights[i],mask|(1<<(edge_count-1-i)),count+1,overlap+(i in baseline_ids))
    visit(0,0,0,0,0,0)
    return front


def global_frontiers(fronts,K):
    # State: primary value, canonical mask, maximum B overlap + canonical mask,
    # primary-optimum multiplicity capped at 2, keep-optimum multiplicity cap 2.
    dp={0:dict(value=0,mask=0,keep=0,keep_mask=0,primary_count=1,keep_count=1)}
    for front in fronts:
        new={}
        for k0,previous in sorted(dp.items()):
            for k,local in sorted(front.items()):
                total=k0+k
                if total>K:continue
                value=previous['value']+local['value'];mask=previous['mask']|local['mask'];keep=previous['keep']+local['keep'];keep_mask=previous['keep_mask']|local['keep_mask']
                ways=min(2,previous['primary_count']*local['primary_count']);keep_ways=min(2,previous['keep_count']*local['keep_count']);old=new.get(total)
                if old is None or value>old['value']:
                    new[total]=dict(value=value,mask=mask,keep=keep,keep_mask=keep_mask,primary_count=ways,keep_count=keep_ways)
                elif value==old['value']:
                    old['primary_count']=min(2,old['primary_count']+ways);old['mask']=max(old['mask'],mask)
                    if keep>old['keep']:old.update(keep=keep,keep_mask=keep_mask,keep_count=keep_ways)
                    elif keep==old['keep']:old['keep_count']=min(2,old['keep_count']+keep_ways);old['keep_mask']=max(old['keep_mask'],keep_mask)
        dp=new
    require(K in dp,'Global K infeasible')
    return dp[K]


def diagnose_solutions(edges,baseline):
    """No GT argument. Keep is an exact secondary objective, never epsilon."""
    start=time.perf_counter();ordered,groups,weights,exp,baseline_ids,counts=prepare(edges,baseline);N=len(ordered);K=len(baseline)
    fronts=[];domain_audit=[];d_mask=0;dk_mask=0;d_value=0;D_multiple=False;dk_overlap=0
    for domain,ids in sorted(groups.items()):
        front=frontier_for_domain(ordered,ids,weights,baseline_ids,N);fronts.append(front);k=counts[domain]
        require(k in front,'Original B domain quota infeasible')
        best=front[k];base_value=sum(weights[i] for i in ids if i in baseline_ids)
        require(best['value']>=base_value,'D local optimum below B')
        d_value+=best['value'];d_mask|=best['mask'];dk_mask|=best['keep_mask'];dk_overlap+=best['keep'];D_multiple|=best['primary_count']>1
        score_values=[ordered[i]['score'] for i in ids];score_counts=Counter(score_values)
        rows=defaultdict(list);cols=defaultdict(list)
        for i in ids:rows[ordered[i]['source']].append(ordered[i]['score']);cols[ordered[i]['target']].append(ordered[i]['score'])
        domain_audit.append(dict(source=domain[0],target=domain[1],B_count=k,edge_count=len(ids),source_count=len(rows),target_count=len(cols),
            score_mean=math.fsum(score_values)/len(score_values),score_max=max(score_values),score_min=min(score_values),
            repeated_score_excess=len(score_values)-len(score_counts),edges_in_tied_score_groups=sum(n for n in score_counts.values() if n>1),
            row_max_ties=sum(v.count(max(v))>1 for v in rows.values()),row_count=len(rows),column_max_ties=sum(v.count(max(v))>1 for v in cols.values()),column_count=len(cols),
            B_primary_numerator=base_value,D_primary_numerator=best['value'],B_optimal_at_fixed_domain_k=base_value==best['value'],
            frontiers={str(n):dict(objective_numerator=v['value'],optimum_count=v['primary_count'],unique=v['primary_count']==1,maximum_B_overlap=v['keep'],keep_optimum_count=v['keep_count']) for n,v in sorted(front.items())},
            marginal_numerators={str(n):front[n]['value']-front[n-1]['value'] for n in sorted(front) if n>0 and n-1 in front}))
    global_best=global_frontiers(fronts,K)
    def rows(mask):return [r for i,r in enumerate(ordered) if mask&(1<<(N-1-i))]
    solutions={'B':sorted(baseline,key=canonical_key),'D':rows(d_mask),'D_keep':rows(dk_mask),'G':rows(global_best['mask']),'G_keep':rows(global_best['keep_mask'])}
    objectives={name:objective_numerator(selected,exp) for name,selected in solutions.items()}
    require(objectives['G']==objectives['G_keep']>=objectives['D']==objectives['D_keep']>=objectives['B'],'Exact G>=D>=B or keep objective equality failed')
    emap={(r['source'],r['target']):r for r in ordered}
    for name,selected in solutions.items():
        require(len(selected)==K and len({r['source'] for r in selected})==len({r['target'] for r in selected})==K,'Cardinality / one-to-one failed: '+name)
        for r in selected:require((r['source'],r['target']) in emap and emap[(r['source'],r['target'])]['score']==r['score'],'Edge inclusion / score changed')
        if name in ['D','D_keep']:require(Counter(domain_key(r) for r in selected)==Counter(domain_key(r) for r in baseline),'D per-domain count differs from B')
    for a in domain_audit:
        domain=(a['source'],a['target'])
        a.update({name+'_count':sum(domain_key(r)==domain for r in selected) for name,selected in solutions.items()})
    return dict(solutions=solutions,denominator_exponent=exp,objective_numerators=objectives,domain_audit=domain_audit,K=K,domain_independence_verified=True,
                D_has_multiple_primary_optima=D_multiple,G_has_multiple_primary_optima=global_best['primary_count']>1,G_primary_optimum_count_capped2=global_best['primary_count'],
                D_keep_overlap=dk_overlap,G_keep_overlap=global_best['keep'],G_keep_optimum_count_capped2=global_best['keep_count'],
                solve_seconds=time.perf_counter()-start)


def set_transition(before,after):
    old={(r['source'],r['target']) for r in before};new={(r['source'],r['target']) for r in after}
    common=old&new;added=new-old;removed=old-new
    require((common|removed)==old and (common|added)==new and not common&added and not common&removed,'Set reconstruction failed')
    return dict(common=sorted(common),added=sorted(added),removed=sorted(removed))

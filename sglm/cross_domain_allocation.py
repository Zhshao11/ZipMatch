"""Opt-in, GT-free allocation controls over a single canonical local frontier.

C uses exact rational centering; H uses the installed SciPy/HiGHS integer MIP.
No production module imports this file. Raw edge records are returned unchanged.
"""
from collections import Counter
from fractions import Fraction
from functools import reduce
import math
import time
import numpy as np
from .member_score_diagnosis import prepare, frontier_for_domain, require, domain_key
from .fixed_k_matching import objective_numerator


def occupancy_mask(rows, side, coordinates):
    """Same 4x4 grid as prior audit: clip(int(x / 255 * 4), 0, 3)."""
    mask = 0
    for row in rows:
        xy = coordinates[side][row[side]]
        require(len(xy) == 2 and all(math.isfinite(float(x)) for x in xy), 'Invalid actual member coordinates')
        x, y = [max(0, min(3, int(float(v) / 255 * 4))) for v in xy]
        mask |= 1 << (4*y+x)
    return mask


def masks_for_counts(tables, counts):
    source = target = 0
    for table, k in zip(tables, counts):
        source |= table['options'][k]['source_mask']
        target |= table['options'][k]['target_mask']
    return source, target


def allocation_dp(tables, K, field):
    # Global ties: lexicographically larger cardinality vector, sorted domain IDs.
    # Local ties: lexicographically smallest original member-edge set (frozen).
    dp = {0: (0, (), 0)}
    for table in tables:
        new = {}
        for total, (value, counts, mask) in sorted(dp.items()):
            for k, option in sorted(table['options'].items()):
                n = total+k
                if n > K:
                    continue
                candidate = (value+option[field], counts+(k,), mask | option['mask'])
                if n not in new or candidate[:2] > new[n][:2]:
                    new[n] = candidate
        dp = new
    require(K in dp, 'K infeasible')
    return dp[K]


def build_tables(edges, baseline, coordinates):
    begin = time.perf_counter()
    ordered, groups, weights, exponent, baseline_ids, counts = prepare(edges, baseline)
    require(set(coordinates) == {'source','target'}, 'Explicit two-sided coordinates required')
    for row in ordered:
        for side in ['source','target']:
            require(row[side] in coordinates[side], 'Missing actual member coordinate')
    tables = []
    for domain, ids in sorted(groups.items()):
        front = frontier_for_domain(ordered, ids, weights, baseline_ids, len(ordered))
        tables.append(dict(domain=domain, B_count=counts[domain], edge_count=len(ids),
                           score_sum_integer=sum(weights[i] for i in ids), front=front))
    enumeration_seconds = time.perf_counter()-begin
    begin = time.perf_counter()
    # LCM of candidate edge counts, never an approximate mean.
    scale = math.lcm(*(t['edge_count'] for t in tables)) if tables else 1
    for t in tables:
        options = {}
        for k, f in sorted(t.pop('front').items()):
            rows = [r for i,r in enumerate(ordered) if f['mask'] & (1 << (len(ordered)-1-i))]
            options[k] = dict(raw=f['value'], centered=f['value']*scale-k*t['score_sum_integer']*(scale//t['edge_count']),
                              mask=f['mask'], source_mask=occupancy_mask(rows,'source',coordinates),
                              target_mask=occupancy_mask(rows,'target',coordinates), optimum_count=f['primary_count'])
        t['options'] = options
    return dict(ordered=ordered,tables=tables,exponent=exponent,mean_lcm=scale,K=len(baseline),
                local_enumeration_seconds=enumeration_seconds,mean_coverage_table_seconds=time.perf_counter()-begin,
                centered_denominator_bits=((1<<exponent)*scale).bit_length(),
                maximum_centered_numerator_bits=max((abs(o['centered']).bit_length() for t in tables for o in t['options'].values()),default=0))


def _safe_integer_coefficients(tables):
    values = [o['raw'] for t in tables for o in t['options'].values()]
    divisor = reduce(math.gcd, (abs(v) for v in values), 0) or 1
    bound = sum(max(abs(o['raw']//divisor) for o in t['options'].values()) for t in tables)
    require(bound < 2**50, 'H integer objective exceeds certified binary64 range')
    return divisor,bound


def _solve_coverage_in_process(tables, K, d_counts, g_counts, settings):
    """Known D0 incumbent survives solver timeout/error, with explicit status.

    Primary integer objective, then exact-primary equality and lexicographic
    cardinality tie stages. HiGHS proof is a floating-interface solver certificate;
    feasibility and integer objectives are checked independently and exactly.
    """
    from scipy.optimize._highspy import _core as h
    import scipy
    begin = time.perf_counter()
    limit = float(settings['time_limit_seconds'])
    require(limit >= 0 and settings['threads'] == 1, 'Invalid frozen solver settings')
    source_ref,target_ref = masks_for_counts(tables,d_counts)
    Ls,Lt = source_ref.bit_count(),target_ref.bit_count()
    def value(ks):return sum(t['options'][k]['raw'] for t,k in zip(tables,ks))
    def feasible(ks):
        if len(ks)!=len(tables) or sum(ks)!=K or any(k not in t['options'] for t,k in zip(tables,ks)):return False
        a,b=masks_for_counts(tables,ks)
        return a.bit_count()>=Ls and b.bit_count()>=Lt
    require(feasible(d_counts), 'D0 not H-feasible')
    best = tuple(d_counts); best_value=value(best); upper=value(g_counts)
    audit=dict(solver='SciPy bundled HiGHS',scipy=scipy.__version__,highs=f'{h.HIGHS_VERSION_MAJOR}.{h.HIGHS_VERSION_MINOR}.{h.HIGHS_VERSION_PATCH}',
               settings=dict(settings),source_lower_bound=Ls,target_lower_bound=Lt,
               D0_objective_integer=best_value,G0_upper_bound_integer=upper,
               primary_proven_optimal=False,canonical_tie_complete=False,stages=[],exception=None)
    def finish(status):
        require(feasible(best) and value(best)>=value(d_counts), 'Illegal H incumbent')
        audit.update(status=status,counts=list(best),best_feasible_objective_integer=value(best),
                     exact_verified=True,returned_D0=best==tuple(d_counts),initial_objective_unimproved=value(best)==value(d_counts),
                     upper_bound_integer=upper,absolute_integer_gap=upper-value(best),
                     relative_gap=(upper-value(best))/max(1,abs(value(best))),wall_seconds=time.perf_counter()-begin)
        return list(best),audit
    # Exact DP upper-bound solution is already feasible: no MIP is necessary.
    if feasible(g_counts):
        best=tuple(g_counts);audit.update(primary_proven_optimal=True,canonical_tie_complete=True)
        return finish('optimal_G0_feasible')
    if limit == 0:
        return finish('time_limit_D0_incumbent')
    divisor,bound=_safe_integer_coefficients(tables)
    audit.update(objective_integer_gcd=divisor,max_abs_objective_sum_integer=bound,objective_safety_limit=2**50)
    options=[(di,k,o) for di,t in enumerate(tables) for k,o in sorted(t['options'].items())]
    nz=len(options);n=nz+32;domaincols=[[] for _ in tables]
    for j,(di,k,o) in enumerate(options):domaincols[di].append(j)
    rows=[];lower=[];up=[]
    def add(row,lo,hi):rows.append(row);lower.append(lo);up.append(hi)
    for cols in domaincols:add({j:1 for j in cols},1,1)
    add({j:k for j,(_,k,_) in enumerate(options)},K,K)
    # y<=sum(covering z) AND y>=each covering z gives exact OR occupancy.
    for side in range(2):
        for cell in range(16):
            y=nz+16*side+cell;field=['source_mask','target_mask'][side]
            cols=[j for j,(_,_,o) in enumerate(options) if o[field] & (1<<cell)]
            add({y:1,**{j:-1 for j in cols}},-math.inf,0)
            for j in cols:add({y:1,j:-1},0,math.inf)
    add({nz+j:1 for j in range(16)},Ls,math.inf)
    add({nz+16+j:1 for j in range(16)},Lt,math.inf)
    costs=[-o['raw']//divisor for _,_,o in options]+[0]*32
    def initial(ks):
        v=np.zeros(n)
        for j,(di,k,_) in enumerate(options):v[j]=int(ks[di]==k)
        a,b=masks_for_counts(tables,ks)
        for side,mask in enumerate([a,b]):
            for bit in range(16):v[nz+16*side+bit]=int(bool(mask&(1<<bit)))
        return v
    solver=None
    def checked(status,label):require(status==h.HighsStatus.kOk,'HiGHS '+label+': '+str(status))
    try:
        solver=h._Highs()
        for name,v in dict(output_flag=False,threads=1,random_seed=int(settings['seed']),mip_rel_gap=0.,mip_abs_gap=0.,
                           mip_feasibility_tolerance=1e-7,primal_feasibility_tolerance=1e-7,parallel='off').items():
            checked(solver.setOptionValue(name,v),name)
        lp=h.HighsLp();lp.num_col_=n;lp.num_row_=len(rows);lp.col_cost_=costs;lp.col_lower_=[0.]*n;lp.col_upper_=[1.]*n
        lp.row_lower_=lower;lp.row_upper_=up;lp.integrality_=[h.HighsVarType.kInteger]*n
        matrix=h.HighsSparseMatrix();matrix.num_col_=n;matrix.num_row_=len(rows);matrix.format_=h.MatrixFormat.kRowwise
        starts=[0];indices=[];vals=[]
        for row in rows:
            for j,v in sorted(row.items()):indices.append(j);vals.append(float(v))
            starts.append(len(indices))
        matrix.start_=starts;matrix.index_=indices;matrix.value_=vals;lp.a_matrix_=matrix
        checked(solver.passModel(lp),'passModel')
        def warm(ks):checked(solver.setSolution(n,np.arange(n,dtype=np.int32),initial(ks)),'D0/incumbent warm start')
        warm(best)
        def run_stage(label):
            remaining=max(.000001,limit-(time.perf_counter()-begin))
            checked(solver.setOptionValue('time_limit',remaining),'time limit')
            checked(solver.run(),'run')
            info=solver.getInfo();status=solver.getModelStatus();sol=solver.getSolution()
            stage=dict(label=label,status=solver.modelStatusToString(status),objective=info.objective_function_value,
                       dual_bound=info.mip_dual_bound,gap=info.mip_gap,nodes=info.mip_node_count,
                       has_solution=sol.value_valid,elapsed_seconds=time.perf_counter()-begin)
            audit['stages'].append(stage)
            candidate=None
            if sol.value_valid:
                x=np.asarray(sol.col_value)
                require(len(x)==n and np.isfinite(x).all() and np.max(abs(x-np.rint(x)))<=1e-6,'Nonintegral H output')
                candidate=[]
                for cols in domaincols:
                    selected=[j for j in cols if x[j]>.5]
                    require(len(selected)==1,'H domain not one-hot')
                    candidate.append(options[selected[0]][1])
                require(feasible(candidate),'H exact coverage/cardinality failure')
                expected=initial(candidate)
                require(np.array_equal(np.rint(x),expected),'H false occupancy indicator')
            return status,candidate,info
        status,candidate,info=run_stage('raw_primary')
        if candidate is not None and (value(candidate),tuple(candidate))>(best_value,best):best=tuple(candidate);best_value=value(best)
        if math.isfinite(info.mip_dual_bound):
            # Conservative integer ceiling; never claim a rational proof from LP arithmetic.
            upper=min(upper,math.ceil(-info.mip_dual_bound*divisor+1e-6))
        require(upper>=best_value,'Solver bound below exact incumbent')
        if status!=h.HighsModelStatus.kOptimal:return finish('time_limit_feasible' if status==h.HighsModelStatus.kTimeLimit else 'solver_nonoptimal_feasible')
        require(candidate is not None and value(candidate)==best_value,'Optimal solver lost incumbent')
        audit['primary_proven_optimal']=True;upper=best_value
        # Fix EXACT integer primary objective; stable allocation tie vector.
        def add_row(row,lo,hi):
            items=sorted(row.items())
            checked(solver.addRow(float(lo),float(hi),len(items),np.array([j for j,v in items],dtype=np.int32),np.array([v for j,v in items],dtype=float)),'tie equality')
        add_row({j:o['raw']//divisor for j,(_,_,o) in enumerate(options)},best_value//divisor,best_value//divisor)
        for start in range(0,len(tables),12):
            if time.perf_counter()-begin>=limit:return finish('optimal_primary_tie_time_limit')
            stop=min(len(tables),start+12);tie={}
            for j,(di,k,o) in enumerate(options):
                if start<=di<stop:tie[j]=k*5**(stop-1-di)
            c=np.zeros(n)
            for j,v in tie.items():c[j]=-v
            checked(solver.changeColsCost(n,np.arange(n,dtype=np.int32),c),'tie cost');warm(best)
            status,candidate,info=run_stage(f'lex_domains_{start}_{stop}')
            if candidate is not None:
                require(value(candidate)==best_value,'Tie changed exact primary')
                best=max(best,tuple(candidate))
            if status!=h.HighsModelStatus.kOptimal:return finish('optimal_primary_tie_time_limit')
            block=sum(k*5**(stop-1-i) for i,k in enumerate(best) if start<=i<stop)
            add_row(tie,block,block)
        audit['canonical_tie_complete']=True
        return finish('optimal_mip')
    except Exception as exc:
        audit['exception']=dict(type=type(exc).__name__,message=str(exc))
        # Explicit exception incumbent, NEVER called an optimal solver result.
        audit['primary_proven_optimal']=False;audit['canonical_tie_complete']=False
        upper=value(g_counts)
        return finish('solver_exception_feasible_incumbent')



def solve_coverage(tables,K,d_counts,g_counts,settings):
    """Per-pair native-library isolation, retaining an exact known incumbent.

    Child startup/IPC is part of the 60s budget and measured module cost. No GPU
    arrays, images, truth, localization or backend result enters this worker.
    """
    if not settings.get('isolate_h_process',False):
        return _solve_coverage_in_process(tables,K,d_counts,g_counts,settings)
    import json,os,subprocess,sys
    begin=time.perf_counter()
    data=dict(tables=tables,K=K,d_counts=list(d_counts),g_counts=list(g_counts),settings=settings)
    env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='')
    source,target=masks_for_counts(tables,d_counts)
    value=lambda ks:sum(t['options'][k]['raw'] for t,k in zip(tables,ks))
    try:
        run=subprocess.run([sys.executable,'-m','sglm.cross_domain_allocation_worker'],input=json.dumps(data),
                           capture_output=True,text=True,timeout=settings['time_limit_seconds'],env=env)
        require(run.returncode==0,'H worker exit '+str(run.returncode)+': '+run.stderr[-2000:])
        counts,audit=json.loads(run.stdout)
        require(len(counts)==len(tables) and sum(counts)==K and all(k in t['options'] for t,k in zip(tables,counts)),'Worker cardinality/domain invalid')
        sm,tm=masks_for_counts(tables,counts)
        require(sm.bit_count()>=source.bit_count() and tm.bit_count()>=target.bit_count(),'Worker coverage invalid')
        require(value(g_counts)>=value(counts)>=value(d_counts),'Worker raw score invalid')
        audit.update(worker_isolated=True,worker_wall_seconds=audit['wall_seconds'],wall_seconds=time.perf_counter()-begin)
        return counts,audit
    except Exception as exc:
        upper=value(g_counts);lower=value(d_counts)
        return list(d_counts),dict(solver='SciPy bundled HiGHS isolated worker',settings=dict(settings),
            source_lower_bound=source.bit_count(),target_lower_bound=target.bit_count(),
            D0_objective_integer=lower,G0_upper_bound_integer=upper,primary_proven_optimal=False,
            canonical_tie_complete=False,stages=[],exception=dict(type=type(exc).__name__,message=str(exc)),
            status='worker_timeout_D0_incumbent' if isinstance(exc,subprocess.TimeoutExpired) else 'worker_exception_D0_incumbent',
            counts=list(d_counts),best_feasible_objective_integer=lower,exact_verified=True,returned_D0=True,
            initial_objective_unimproved=True,upper_bound_integer=upper,absolute_integer_gap=upper-lower,
            relative_gap=(upper-lower)/max(1,abs(lower)),wall_seconds=time.perf_counter()-begin,worker_isolated=True)

def solve_controls(edges,baseline,coordinates,settings):
    begin=time.perf_counter();data=build_tables(edges,baseline,coordinates);tables=data['tables'];ordered=data['ordered'];K=data['K'];exp=data['exponent'];scale=data['mean_lcm']
    d_counts=[t['B_count'] for t in tables]
    requested=settings.get('requested_methods',['D0','G0','C','H'])
    require(requested and set(requested)<={'D0','G0','C','H'},'Unknown explicit control mode')
    g_counts=d_counts;g_seconds=c_seconds=0.;h_audit=None
    countmap={'D0':d_counts} if 'D0' in requested else {}
    if 'G0' in requested or 'H' in requested:
        start=time.perf_counter();gv,g_counts,_=allocation_dp(tables,K,'raw');g_seconds=time.perf_counter()-start
        if 'G0' in requested:countmap['G0']=g_counts
    if 'C' in requested:
        start=time.perf_counter();cv,c_counts,_=allocation_dp(tables,K,'centered');c_seconds=time.perf_counter()-start
        countmap['C']=c_counts
    if 'H' in requested:
        h_counts,h_audit=solve_coverage(tables,K,d_counts,g_counts,settings);countmap['H']=h_counts
    solutions={'B':sorted(baseline,key=lambda r:(r['source'],r['target']))};audit={}
    for name,counts in countmap.items():
        mask=0
        for t,k in zip(tables,counts):mask |= t['options'][k]['mask']
        rows=[r for i,r in enumerate(ordered) if mask & (1<<(len(ordered)-1-i))]
        require(len(rows)==K and len({r['source'] for r in rows})==len({r['target'] for r in rows})==K,'K / one-to-one violation')
        for t,k in zip(tables,counts):
            actual=[r for r in rows if domain_key(r)==t['domain']]
            require(len(actual)==k and objective_numerator(actual,exp)==t['options'][k]['raw'],'Output differs from M_d(k)')
        solutions[name]=rows
    for name,rows in solutions.items():
        counts=[sum(domain_key(r)==t['domain'] for r in rows) for t in tables]
        sm=occupancy_mask(rows,'source',coordinates);tm=occupancy_mask(rows,'target',coordinates)
        centered=sum(Fraction(objective_numerator([r for r in rows if domain_key(r)==t['domain']],exp),1)-Fraction(counts[i]*t['score_sum_integer'],t['edge_count']) for i,t in enumerate(tables))
        audit[name]=dict(counts=list(counts),raw_numerator=objective_numerator(rows,exp),centered_numerator=centered.numerator,centered_denominator=centered.denominator*(1<<exp),source_mask=sm,target_mask=tm,source_occupied=sm.bit_count(),target_occupied=tm.bit_count(),active_domains=sum(k>0 for k in counts),emptied_vs_B=sum(k==0 and t['B_count']>0 for t,k in zip(tables,counts)))
    if 'H' in requested:
        d_raw=sum(t['options'][k]['raw'] for t,k in zip(tables,d_counts));g_raw=sum(t['options'][k]['raw'] for t,k in zip(tables,g_counts))
        require(g_raw>=audit['H']['raw_numerator']>=d_raw,'Raw G0>=H>=D0 failed')
        sm,tm=masks_for_counts(tables,d_counts)
        require(audit['H']['source_occupied']>=sm.bit_count() and audit['H']['target_occupied']>=tm.bit_count(),'H coverage below D0')
    data.pop('ordered');data.update(solutions=solutions,method_audit=audit,H_solver=h_audit,
          G0_DP_seconds=g_seconds,C_DP_seconds=c_seconds,total_selection_seconds=time.perf_counter()-begin,
          global_tie_rule='lexicographically larger k vector in sorted domain(member-representative-ID) order; local canonical member-edge IDs',
          no_GT_input=True)
    for t in tables:
        for o in t['options'].values():o.pop('mask')
    return data

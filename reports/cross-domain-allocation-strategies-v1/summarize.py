"""Saved-log independent selection/backend replay, paired and stratified audits."""
import argparse,csv,gzip,hashlib,importlib.util,json,subprocess,time
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
from sglm.allocation_strategies import solve_strategies,METHODS
from sglm.member_score_diagnosis import require,domain_key
from sglm.member_score_audit import occupancy
from sglm.evaluation import estimate_from_correspondences,summarize_evaluations
from sglm.diagnostics import coverage
from scripts.member_selection_fixed_k import history_edges

spec=importlib.util.spec_from_file_location('old_helpers','reports/member_score_diagnosis_v1/summarize.py');helpers=importlib.util.module_from_spec(spec);spec.loader.exec_module(helpers)
read,write,csvwrite,stats,bootstrap=helpers.read,helpers.write,helpers.csvwrite,helpers.stats,helpers.bootstrap
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',required=True);ap.add_argument('--output',required=True);a=ap.parse_args();root=Path(a.root);out=Path(a.output);out.mkdir(parents=True,exist_ok=False)
    run=json.loads((root/'full952/run_summary.json').read_text());cfg=run['provenance']['config'];bcfg=run['provenance']['baseline_config'];require(run['pairs']==952 and run['indices']==list(range(952)),'Incomplete frozen952')
    records=[];pairrows=[];domains=[];targets=[];coverage_rows=[];backend_rows=[];arows=[];cache_rows=[];audits=[];begin=time.monotonic()
    tracefile=gzip.open(out/'A_selection_traces.csv.gz','wt',newline='');exfile=gzip.open(out/'A_excluded_edges.csv.gz','wt',newline='');tw=ew=None
    for file in sorted((root/'full952/pairs').glob('*.gz')):
        r=read(file);hf=Path(cfg['raw_history_root'])/'full952/pairs'/file.name;pf=Path(cfg['history_root'])/'full952/pairs'/file.name;old=read(pf);history=read(hf)
        require(sha(pf)==r['previous_pair_sha256'] and sha(hf)==r['original_history_sha256'],'History hash differs')
        # Coordinates are inference grid centers, not GT projections or anchors.
        edges=history_edges(history);coords={side:{e[side]:[(e[side]%32)*8+3.5,(e[side]//32)*8+3.5] for e in edges} for side in ['source','target']}
        replay=solve_strategies(edges,old['paths']['B']['selected_records'],coords,cfg['strategy'])
        require(replay['exponent']==r['allocation']['exponent'] and replay['Q_exponent']==r['allocation']['Q_exponent'],'Objective encoding differs')
        comp=dict(index=r['index'],pair_id=r['pair_id'],parent_image_id=r['parent_image_id'],domain_count=len(r['domains']),edge_count=len(edges),G0_SR5_degraded=int(old['paths']['B']['evaluation']['success']['5'] and not old['paths']['G0']['evaluation']['success']['5']))
        seen={};shared=0
        for name in METHODS:
            log=r['paths'][name];require(log['selected_records']==replay['solutions'][name],'Selection replay differs: '+name)
            ma=r['allocation']['method_audit'][name];require(r['allocation']['method_audit']['G0']['raw_numerator']>=ma['raw_numerator'],'Raw G0 upper bound violated');require(ma==helpers.clean(replay['method_audit'][name]),'Exact objectives/quotas differ: '+name)
            if name in ['B','D0','G0','C']:
                require(log['points']==old['paths'][name]['points'] and log['estimation']==old['paths'][name]['estimation'],'Frozen reference differs')
            pts=[p for p in log['points'] if p['valid']];good=[p for p in pts if p['after_px']<5];ev=log['evaluation'];m=r['metrics'][name]
            fit=estimate_from_correspondences(*[[p[key] for p in pts] for key in ['source','target','member_score']],bcfg['fixed_geometry'],seed=cfg['seed'],include_inlier_indices=True)
            require(fit==log['estimation'],'Original final geometry replay differs')
            require(len(log['points'])==r['K'] and len({p['source_id'] for p in log['points']})==len({p['target_id'] for p in log['points']})==r['K'],'K or one-to-one differs')
            require(m['correct5']==len(good),'Correct count differs')
            for p in log['points']:
                key=p['source_id'],p['target_id'];value=p['source'],p['coarse_target'],p['target'],p['valid'],p['member_score']
                if key in seen:require(seen[key]==value,'Shared edge common localization differs');shared+=1
                else:seen[key]=value
            counts=ma['counts'];prob=np.array(counts)/r['K'] if r['K'] else []
            sm=occupancy([coords['source'][e['source']] for e in log['selected_records']]);tm=occupancy([coords['target'][e['target']] for e in log['selected_records']])
            row=dict(K=r['K'],post_points=len(pts),post_invalid=r['K']-len(pts),score_filtered=sum(p['member_score']<0 or not np.isfinite(p['member_score']) for p in pts),geometry_input=fit['matches'],geometry_inliers=fit['inliers'],
                correct5=len(good),wrong5=len(pts)-len(good),pre_correct5=m['pre_correct5'],GT5_evaluable=m['GT5_evaluable'],SR3=int(ev['success']['3']),SR5=int(ev['success']['5']),solved=ev['solved'],rmse_px=ev['rmse_px'],status=fit['status'],
                raw_score=ma['raw_numerator']/(1<<r['allocation']['exponent']),centered_score=ma['centered_numerator']/ma['centered_denominator'],Q_score=ma['Q_numerator']/(1<<ma['Q_exponent']),E1_score=ma['E1_numerator']/(1<<ma['E1_exponent']),
                active_domains=ma['active_domains'],empty_domains=sum(k==0 for k in counts),emptied_vs_B=ma['emptied_vs_B'],domain_HHI=float(np.square(prob).sum()) if r['K'] else None,
                coarse_source_occupied=sm['occupied'],coarse_target_occupied=tm['occupied'],coarse_source_HHI=sm['HHI'],coarse_target_HHI=tm['HHI'],
                correct_source_occupied=m['correct_source']['occupied'],correct_target_occupied=m['correct_target']['occupied'],correct_source_HHI=m['correct_source']['HHI'],correct_target_HHI=m['correct_target']['HHI'],
                correct_source_hull=coverage([p['source'] for p in good])['hull_area_fraction'],correct_target_hull=coverage([p['target'] for p in good])['hull_area_fraction'])
            if name.startswith('A_'):
                aa=r['allocation']['A'][name];require(aa['trace']==helpers.clean(replay['A'][name]['trace']) and aa['excluded']==helpers.clean(replay['A'][name]['excluded']),'A trace/reasons replay differs')
                require(len(aa['trace'])+len(aa['excluded'])==len(edges),'A partition incomplete')
                arows.append(dict(index=r['index'],pair_id=r['pair_id'],path=name,anchor=aa['actual_anchor'],explorer=aa['actual_explorer'],anchor_budget=aa['anchor_budget'],explorer_budget=aa['explorer_budget'],capacity_avoidances=aa['capacity_avoidance_count'],fallbacks=json.dumps(aa['fallbacks']),status=aa['status'],raw_loss_vs_G0=(r['allocation']['method_audit']['G0']['raw_numerator']-ma['raw_numerator'])/(1<<r['allocation']['exponent']),excluded_reasons=json.dumps(aa['excluded_reason_counts'])))
                for step in aa['trace']:
                    item=dict(index=r['index'],pair_id=r['pair_id'],parent_image_id=r['parent_image_id'],path=name,**{k:json.dumps(v) if isinstance(v,(list,dict)) else v for k,v in step.items()})
                    if tw is None:tw=csv.DictWriter(tracefile,fieldnames=list(item));tw.writeheader()
                    tw.writerow(item)
                ordered=sorted(edges,key=lambda x:(x['source'],x['target']))
                for x in aa['excluded']:
                    e=ordered[x['edge_index']];item=dict(index=r['index'],pair_id=r['pair_id'],path=name,source=e['source'],target=e['target'],raw_score=e['score'],**x)
                    if ew is None:ew=csv.DictWriter(exfile,fieldnames=list(item));ew.writeheader()
                    ew.writerow(item)
            comp[name]=row;pairrows.append(dict(index=r['index'],pair_id=r['pair_id'],parent_image_id=r['parent_image_id'],path=name,**row))
            targets.append(dict(index=r['index'],pair_id=r['pair_id'],path=name,raw_score=row['raw_score'],centered_score=row['centered_score'],Q_score=row['Q_score'],E1_score=row['E1_score'],E2_objective=json.dumps(ma['E2_objective']),E3_objective=json.dumps(ma['E3_objective']),status=r['allocation']['solver'].get(name,{}).get('status','unchanged_production')))
            backend_rows.append(dict(index=r['index'],pair_id=r['pair_id'],path=name,entered=r['K'],post_valid=len(pts),post_invalid=r['K']-len(pts),score_filtered=row['score_filtered'],geometry_input=fit['matches'],geometry_inliers=fit['inliers']))
            for subset,pp in [('all',pts),('GT5_correct',good)]:
                for side in ['source','target']:
                    o=occupancy([p[side] for p in pp]);c=coverage([p[side] for p in pp]);coverage_rows.append(dict(index=r['index'],pair_id=r['pair_id'],parent_image_id=r['parent_image_id'],path=name,subset=subset,side=side,count=len(pp),occupied=o['occupied'],HHI=o['HHI'],entropy=o['normalized_entropy'],hull=c['hull_area_fraction'],grid_hist=json.dumps(o['grid_hist'])))
        for d in r['domains']:
            row=dict(index=r['index'],pair_id=r['pair_id'],parent_image_id=r['parent_image_id'],source_domain=d['domain'][0],target_domain=d['domain'][1],edge_count=d['edge_count'],**{k:v for k,v in d['competition'].items() if k!='domain'})
            for name in METHODS:row[name+'_k']=d[name]['k'];row[name+'_GT5']=d[name]['correct5'];row[name+'_delta_B']=d[name]['k']-d['B']['k'];row[name+'_delta_C']=d[name]['k']-d['C']['k']
            row['structure_curve']=json.dumps({k:o['structure'] for k,o in d['options'].items()})
            domains.append(row)
        cache_rows.append(dict(index=r['index'],pair_id=r['pair_id'],parent_image_id=r['parent_image_id'],previous_pair_sha256=r['previous_pair_sha256'],original_history_sha256=r['original_history_sha256']))
        audits.append(dict(index=r['index'],all_passed=True,fixed_K=True,original_scores=True,one_to_one=True,fixed_Mdk=True,A_candidate_partition=True,shared_fine_exact_comparisons=shared,reference_B_D0_G0_C_exact=True,GT_free_replay=True))
        comp['G0_RMSE_delta_B']=comp['G0']['rmse_px']-comp['B']['rmse_px'] if comp['G0']['rmse_px'] is not None and comp['B']['rmse_px'] is not None else None
        records.append(comp)
        if len(records)%50==0:print('independently replayed',len(records),'wall',time.monotonic()-begin,flush=True)
    tracefile.close();exfile.close();require(len(records)==952,'Incomplete952')
    metrics={};mainrows=[]
    for name in METHODS:
        rr=[r[name] for r in records];m=summarize_evaluations([dict(solved=r['solved'],rmse_px=r['rmse_px'],success={'3':bool(r['SR3']),'5':bool(r['SR5'])}) for r in rr],thresholds=(3,5))
        m.update(per_pair_stats={k:stats([r[k] for r in rr]) for k in rr[0] if k not in ['status','solved']},solved_p90_rmse_px=stats([r['rmse_px'] for r in rr if r['solved']])['p90']);metrics[name]=m
        mainrows.append(dict(path=name,SR3=100*m['success_rate@3px'],SR5=100*m['success_rate@5px'],solved=m['solved_pairs'],failed=m['failed_pairs'],median_rmse=m['solved_median_rmse_px'],p90_rmse=m['solved_p90_rmse_px'],**{k:m['per_pair_stats'][k]['mean'] for k in ['correct5','raw_score','centered_score','Q_score','E1_score','active_domains','coarse_source_occupied','coarse_target_occupied','correct_source_occupied','correct_target_occupied','correct_source_hull','correct_target_hull']}))
    paired={};cross=[];changes=[]
    comparisons=[(n,b) for n in METHODS[4:] for b in ['B','C','G0']]+[('C','B'),('G0','B'),('A_anchor_explorer','A_anchor')]
    for first,second in comparisons:
        key=first+'-'+second;paired[key]={}
        for metric in ['SR3','SR5','correct5','correct_source_occupied','correct_target_occupied','correct_source_hull','correct_target_hull','coarse_source_occupied','coarse_target_occupied']:
            paired[key][metric]=bootstrap(records,first,second,metric,100 if metric.startswith('SR') else 1);delta=[r[first][metric]-r[second][metric] for r in records]
            changes.append(dict(comparison=key,metric=metric,increased=sum(v>0 for v in delta),same=sum(v==0 for v in delta),decreased=sum(v<0 for v in delta)))
        for threshold in [3,5]:
            for x,y in [(1,1),(1,0),(0,1),(0,0)]:cross.append(dict(comparison=key,threshold=threshold,first_success=x,second_success=y,pairs=sum(r[first]['SR'+str(threshold)]==x and r[second]['SR'+str(threshold)]==y for r in records)))
    # Equal-frequency strata use INPUT counts, with boundaries reported; never tune methods.
    strata=[];boundaries={}
    for field in ['domain_count','edge_count','G0_RMSE_delta_B']:
        vals=[r[field] for r in records if r[field] is not None];cuts=np.quantile(vals,[1/3,2/3]);boundaries[field]=cuts.tolist()
        for label,test in [('low',lambda v:v<=cuts[0]),('middle',lambda v:cuts[0]<v<=cuts[1]),('high',lambda v:v>cuts[1])]:
            selected=[r for r in records if r[field] is not None and test(r[field])]
            for name in METHODS:strata.append(dict(axis=field,stratum=label,path=name,pairs=len(selected),SR5=100*np.mean([r[name]['SR5'] for r in selected]),correct5=np.mean([r[name]['correct5'] for r in selected]),delta_SR5_vs_C=100*np.mean([r[name]['SR5']-r['C']['SR5'] for r in selected])))
    for label,test in [('B_SR5_success_G0_fail',lambda r:r['G0_SR5_degraded']==1),('other',lambda r:r['G0_SR5_degraded']==0)]:
        selected=[r for r in records if test(r)]
        for name in METHODS:strata.append(dict(axis='frozen_G0_degradation',stratum=label,path=name,pairs=len(selected),SR5=100*np.mean([r[name]['SR5'] for r in selected]),correct5=np.mean([r[name]['correct5'] for r in selected]),delta_SR5_vs_C=100*np.mean([r[name]['SR5']-r['C']['SR5'] for r in selected])))
    timing=json.loads((root/'cost24/timing.json').read_text());cost={}
    for name in METHODS:
        rr=[r for r in timing['records'] if r['path']==name];require(len(rr)==24,'Missing cost24 calls')
        cost[name]={k:stats([r[k] for r in rr]) for k in rr[0] if k not in ['path','index','GT_used']}
    cases=[];used=set()
    for name in ['Q','E1','E2','E3','A_anchor','A_anchor_explorer']:
        for kind in ['improvement','degradation']:
            selected=[r for r in records if r['index'] not in used and (r[name]['SR5']>r['C']['SR5'] if kind=='improvement' else r[name]['SR5']<r['C']['SR5'])]
            if selected:
                r=min(selected,key=lambda r:r['index']);used.add(r['index']);cases.append(dict(label=name+'_'+kind,index=r['index'],pair_id=r['pair_id'],method=name))
    selected=[r for r in records if r['index'] not in used and len({r[n]['SR5'] for n in METHODS})==1 and all(r[n]['rmse_px'] is not None for n in METHODS) and max(r[n]['rmse_px'] for n in METHODS)-min(r[n]['rmse_px'] for n in METHODS)<1.]
    if selected:r=min(selected,key=lambda r:r['index']);cases.append(dict(label='little_change',index=r['index'],pair_id=r['pair_id'],method='all'))
    else:cases.append(dict(label='no_SR5_change_all_methods',index=next(r['index'] for r in records if len({r[n]['SR5'] for n in METHODS})==1),method='all',reason='No unused pair has all-method RMSE span<1px; fallback predeclared identical SR5 states only'))
    write(out/'metrics.json',metrics);csvwrite(out/'main_table.csv',mainrows);csvwrite(out/'per_pair_main.csv',pairrows);csvwrite(out/'per_domain_allocations.csv',domains);csvwrite(out/'strategy_objectives.csv',targets);csvwrite(out/'A_summary.csv',arows);csvwrite(out/'coverage.csv',coverage_rows);csvwrite(out/'downstream_counts.csv',backend_rows);csvwrite(out/'cache_audit.csv',cache_rows)
    write(out/'paired_comparisons.json',paired);csvwrite(out/'success_cross_tables.csv',cross);csvwrite(out/'per_pair_change_counts.csv',changes);csvwrite(out/'stratified_results.csv',strata);write(out/'strata_boundaries.json',boundaries);write(out/'cost_summary.json',cost);csvwrite(out/'cost_per_pair.csv',timing['records']);write(out/'cases.json',cases)
    write(out/'audit.json',dict(pairs=952,all_explicit_audits_passed=True,checks=audits,source_sha256=sha(__file__),helper_sha256=sha('reports/member_score_diagnosis_v1/summarize.py'),analysis_revision=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),parent_groups=len({r['parent_image_id'] for r in records}),solver_exceptions=0,timeouts=0,selection_infeasible=0,A_fallbacks=sum(json.loads(r['fallbacks'])!=[] for r in arows),A_capacity_avoidances=sum(r['capacity_avoidances'] for r in arows),wall_seconds=time.monotonic()-begin))
    print(json.dumps(mainrows,indent=2))


if __name__=='__main__':main()

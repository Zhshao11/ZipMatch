"""Independently replay frozen allocation inputs and the unchanged final backend."""
import argparse
from collections import Counter,defaultdict
from fractions import Fraction
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import time
import numpy as np
from sglm.cross_domain_allocation import solve_controls
from sglm.member_score_diagnosis import require,domain_key
from sglm.member_score_audit import occupancy
from sglm.evaluation import estimate_from_correspondences,summarize_evaluations
from sglm.diagnostics import coverage
from scripts.member_selection_fixed_k import history_edges

METHODS=['B','D0','G0','C','H']
spec=importlib.util.spec_from_file_location('prior_summary_helpers','reports/member_score_diagnosis_v1/summarize.py')
helpers=importlib.util.module_from_spec(spec);spec.loader.exec_module(helpers)
read,write,csvwrite,stats,bootstrap=helpers.read,helpers.write,helpers.csvwrite,helpers.stats,helpers.bootstrap
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',required=True);ap.add_argument('--output',required=True);a=ap.parse_args()
    root=Path(a.root);out=Path(a.output);out.mkdir(parents=True,exist_ok=False)
    run=json.loads((root/'full952/run_summary.json').read_text());cfg=run['provenance']['config'];baseline_cfg=run['provenance']['baseline_config']
    require(run['pairs']==952 and run['indices']==list(range(952)),'Incomplete run')
    records=[];pairrows=[];domainrows=[];solverrows=[];auditrows=[];coverage_rows=[];backend_rows=[];numerics=[];cache_rows=[];begin=time.monotonic()
    for file in sorted((root/'full952/pairs').glob('*.gz')):
        r=read(file);oldfile=Path(cfg['history_root'])/'full952/pairs'/file.name;rawfile=Path(cfg['raw_history_root'])/'full952/pairs'/file.name
        require(sha(oldfile)==r['previous_pair_sha256'] and sha(rawfile)==r['original_history_sha256'],'Historical hash changed')
        old=read(oldfile);history=read(rawfile)
        edges=history_edges(history);coords={side:{e[side]:e[side+'_xy'] for e in old['edge_audit']} for side in ['source','target']}
        replay=solve_controls(edges,old['paths']['B']['selected_records'],coords,cfg['H_solver'])
        require(replay['exponent']==r['allocation']['exponent'] and replay['mean_lcm']==r['allocation']['mean_lcm'],'Integer encoding differs')
        h=r['allocation']['H_solver']
        for name in METHODS:
            actual=r['paths'][name]['selected_records'];wanted=replay['solutions'][name]
            if name!='H' or (h['primary_proven_optimal'] and h['canonical_tie_complete']):
                require(actual==wanted,'Deterministic selected set differs: '+name)
            else:
                # Nonoptimal outputs remain in the table, not replaced by replay.
                emap={(e['source'],e['target']):e for e in edges}
                require(all(emap.get((e['source'],e['target']))==e for e in actual),'H edge/score differs')
        require(r['paths']['B']==old['paths']['B'],'B cache differs')
        require(r['pair_id']==old['pair_id']==history['pair_id'] and r['parent_image_id']==old['parent_image_id']==history['parent_image_id'],'Pair/parent identity mismatch')
        actual_audit=r['allocation']['method_audit']
        for name in METHODS:
            if name!='H' or (h['primary_proven_optimal'] and h['canonical_tie_complete']):
                require(actual_audit[name]==replay['method_audit'][name],'Exact objective/count/coverage audit differs')
        require(actual_audit['G0']['raw_numerator']>=actual_audit['H']['raw_numerator']>=actual_audit['D0']['raw_numerator'],'Exact primary order failed')
        require(actual_audit['H']['source_occupied']>=actual_audit['D0']['source_occupied'] and actual_audit['H']['target_occupied']>=actual_audit['D0']['target_occupied'],'Coverage failed')
        compact=dict(index=r['index'],pair_id=r['pair_id'],parent_image_id=r['parent_image_id'])
        seen={};shared=0
        for name in METHODS:
            log=r['paths'][name];pts=[p for p in log['points'] if p['valid']];good=[p for p in pts if p['after_px']<5];m=r['metrics'][name];ma=actual_audit[name];ev=log['evaluation']
            source,target,scores=([p[key] for p in pts] for key in ['source','target','member_score'])
            fit=estimate_from_correspondences(source,target,scores,baseline_cfg['fixed_geometry'],seed=cfg['seed'],include_inlier_indices=True)
            require(fit==log['estimation'],'Final backend RANSAC replay differs: '+name)
            require(len(log['points'])==r['K'] and len({p['source_id'] for p in log['points']})==len({p['target_id'] for p in log['points']})==r['K'],'K/one-to-one differs')
            for p in log['points']:
                key=(p['source_id'],p['target_id']);v=(p['source'],p['coarse_target'],p['target'],p['valid'],p['member_score'])
                if key in seen:require(seen[key]==v,'Shared fine-localization differs');shared+=1
                else:seen[key]=v
            require(len(good)==m['correct5'] and len(pts)==m['actual_points'],'Actual GT5 count differs')
            ss=occupancy([coords['source'][e['source']] for e in log['selected_records']]);tt=occupancy([coords['target'][e['target']] for e in log['selected_records']])
            require(ss['occupied']==ma['source_occupied'] and tt['occupied']==ma['target_occupied'],'Coarse member coverage differs')
            domain_counts=ma['counts'];K=r['K'];probs=np.asarray(domain_counts)/K if K else np.array([])
            row=dict(K=K,post_points=len(pts),geometry_input=fit['matches'],geometry_inliers=fit['inliers'],post_invalid=K-len(pts),
                     score_filtered=sum(not np.isfinite(p['member_score']) or p['member_score']<0 for p in pts),
                     correct5=len(good),wrong5=len(pts)-len(good),pre_correct5=m['pre_correct5'],GT5_evaluable=m['GT5_evaluable'],
                     SR3=int(ev['success']['3']),SR5=int(ev['success']['5']),solved=ev['solved'],rmse_px=ev['rmse_px'],status=fit['status'],
                     raw_score=ma['raw_numerator']/(1<<r['allocation']['exponent']),centered_score=ma['centered_numerator']/ma['centered_denominator'],
                     active_domains=sum(k>0 for k in domain_counts),empty_domains=sum(k==0 for k in domain_counts),emptied_vs_B=ma['emptied_vs_B'],
                     domain_HHI=float(np.square(probs).sum()) if K else None,
                     coarse_source_occupied=ss['occupied'],coarse_target_occupied=tt['occupied'],coarse_source_HHI=ss['HHI'],coarse_target_HHI=tt['HHI'],
                     correct_source_occupied=m['correct_source']['occupied'],correct_target_occupied=m['correct_target']['occupied'],
                     correct_source_HHI=m['correct_source']['HHI'],correct_target_HHI=m['correct_target']['HHI'],
                     correct_source_hull=coverage([p['source'] for p in good])['hull_area_fraction'],correct_target_hull=coverage([p['target'] for p in good])['hull_area_fraction'])
            compact[name]=row;pairrows.append(dict(index=r['index'],pair_id=r['pair_id'],parent_image_id=r['parent_image_id'],path=name,**row))
            for subset,pp in [('all',pts),('GT5_correct',good)]:
                for side in ['source','target']:
                    o=occupancy([p[side] for p in pp]);c=coverage([p[side] for p in pp])
                    coverage_rows.append(dict(index=r['index'],pair_id=r['pair_id'],parent_image_id=r['parent_image_id'],path=name,subset=subset,side=side,
                                              count=len(pp),occupied=o['occupied'],HHI=o['HHI'],entropy=o['normalized_entropy'],hull=c['hull_area_fraction'],grid_hist=json.dumps(o['grid_hist'])))
            backend_rows.append(dict(index=r['index'],pair_id=r['pair_id'],path=name,entered=K,post_valid=len(pts),post_invalid=K-len(pts),score_filtered=row['score_filtered'],geometry_input=fit['matches'],geometry_inliers=fit['inliers']))
        for i,d in enumerate(r['domains']):
            row=dict(index=r['index'],pair_id=r['pair_id'],parent_image_id=r['parent_image_id'],source_domain=d['source'],target_domain=d['target'],edge_count=d['edge_count'])
            for name in METHODS:
                row[name+'_k']=d[name]['k'];row[name+'_GT5']=d[name]['actual_GT5'];row[name+'_delta_B']=d[name]['k']-d['B']['k'];row[name+'_delta_G0']=d[name]['k']-d['G0']['k']
            domainrows.append(row)
        stages=h['stages'];solverrows.append(dict(index=r['index'],pair_id=r['pair_id'],status=h['status'],primary_proven_optimal=h['primary_proven_optimal'],canonical_tie_complete=h['canonical_tie_complete'],returned_D0=h['returned_D0'],initial_objective_unimproved=h['initial_objective_unimproved'],
                                                exception=json.dumps(h['exception']),solve_seconds=h['wall_seconds'],source_lower=h['source_lower_bound'],target_lower=h['target_lower_bound'],
                                                source_actual=actual_audit['H']['source_occupied'],target_actual=actual_audit['H']['target_occupied'],best_integer=h['best_feasible_objective_integer'],upper_integer=h['upper_bound_integer'],absolute_integer_gap=h['absolute_integer_gap'],relative_gap=h['relative_gap'],
                                                primary_dual_bound=stages[0]['dual_bound'] if stages else None,primary_solver_gap=stages[0]['gap'] if stages else None,stages=len(stages),max_abs_integer_objective=h.get('max_abs_objective_sum_integer')))
        numerics.append(dict(index=r['index'],mean_lcm=r['allocation']['mean_lcm'],raw_denominator_exponent=r['allocation']['exponent'],centered_denominator_bits=r['allocation']['centered_denominator_bits'],maximum_centered_numerator_bits=r['allocation']['maximum_centered_numerator_bits']))
        cache_rows.append(dict(index=r['index'],pair_id=r['pair_id'],parent_image_id=r['parent_image_id'],previous_pair_sha256=r['previous_pair_sha256'],original_history_sha256=r['original_history_sha256'],D0_same_history_D=r['history_regression']['D0']['same_selection'],G0_same_history_G=r['history_regression']['G0']['same_selection'],G0_history_symmetric_difference=r['history_regression']['G0']['symmetric_difference']))
        auditrows.append(dict(index=r['index'],all_passed=True,shared_edge_exact_comparisons=shared,solver_exception=h['exception'] is not None,H_primary_certified=h['primary_proven_optimal'],H_canonical_complete=h['canonical_tie_complete']))
        records.append(compact)
        if len(records)%100==0:print('replayed',len(records),'wall',time.monotonic()-begin,flush=True)
    require(len(records)==952,'Incomplete summary')
    metrics={};mainrows=[]
    for name in METHODS:
        rows=[r[name] for r in records]
        m=summarize_evaluations([dict(solved=r['solved'],rmse_px=r['rmse_px'],success={'3':bool(r['SR3']),'5':bool(r['SR5'])}) for r in rows],thresholds=(3,5))
        m.update(per_pair_stats={k:stats([r[k] for r in rows]) for k in rows[0] if k not in ['status','solved']},solved_p90_rmse_px=stats([r['rmse_px'] for r in rows if r['solved']])['p90'])
        metrics[name]=m
        mainrows.append(dict(path=name,SR3=100*m['success_rate@3px'],SR5=100*m['success_rate@5px'],solved=m['solved_pairs'],failed=m['failed_pairs'],rmse_median=m['solved_median_rmse_px'],rmse_p90=m['solved_p90_rmse_px'],**{k:m['per_pair_stats'][k]['mean'] for k in ['correct5','post_points','raw_score','centered_score','active_domains','coarse_source_occupied','coarse_target_occupied','correct_source_occupied','correct_target_occupied','correct_source_hull','correct_target_hull']}))
    comparisons=[('C','G0'),('H','G0'),('C','B'),('H','B'),('C','D0'),('H','D0'),('D0','B'),('G0','B')]
    paired={};cross=[];changes=[]
    for first,second in comparisons:
        key=first+'-'+second;paired[key]={}
        for metric in ['SR3','SR5','correct5','correct_source_occupied','correct_target_occupied','correct_source_hull','correct_target_hull','coarse_source_occupied','coarse_target_occupied','raw_score','centered_score']:
            paired[key][metric]=bootstrap(records,first,second,metric,100 if metric in ['SR3','SR5'] else 1)
            delta=[r[first][metric]-r[second][metric] for r in records]
            changes.append(dict(comparison=key,metric=metric,increased=sum(x>0 for x in delta),same=sum(x==0 for x in delta),decreased=sum(x<0 for x in delta)))
        for threshold in [3,5]:
            for x,y in [(1,1),(1,0),(0,1),(0,0)]:cross.append(dict(comparison=key,threshold=threshold,first_success=x,second_success=y,pairs=sum(r[first]['SR'+str(threshold)]==x and r[second]['SR'+str(threshold)]==y for r in records)))
    timing=json.loads((root/'cost24/timing.json').read_text());time_summary={}
    for name in METHODS:
        rows=[r for r in timing['records'] if r['path']==name]
        require(len(rows)==24,'Missing standalone costs')
        time_summary[name]={k:stats([r[k] for r in rows]) for k in rows[0] if k not in ['path','index','GT_used']}
    cases=[];used=set()
    choices=[('C_improvement',lambda r:r['C']['SR5'] and not r['G0']['SR5']),('C_degradation',lambda r:not r['C']['SR5'] and r['G0']['SR5']),
             ('H_improvement',lambda r:r['H']['SR5'] and not r['G0']['SR5']),('H_degradation',lambda r:not r['H']['SR5'] and r['G0']['SR5']),
             ('little_change',lambda r:len({r[n]['SR5'] for n in METHODS})==1 and all(r[n]['rmse_px'] is not None for n in METHODS) and max(r[n]['rmse_px'] for n in METHODS)-min(r[n]['rmse_px'] for n in METHODS)<.5)]
    for label,test in choices:
        eligible=[r for r in records if r['index'] not in used and test(r)]
        if eligible:
            row=min(eligible,key=lambda r:r['index']);used.add(row['index']);cases.append(dict(label=label,index=row['index'],pair_id=row['pair_id']))
        else:cases.append(dict(label=label,index=None,pair_id=None,reason='No sample satisfies predeclared condition'))
    write(out/'metrics.json',metrics);csvwrite(out/'main_table.csv',mainrows);csvwrite(out/'per_pair_main.csv',pairrows);csvwrite(out/'per_domain_allocations.csv',domainrows)
    csvwrite(out/'solver_audit.csv',solverrows);csvwrite(out/'numerical_audit.csv',numerics);csvwrite(out/'cache_and_history_audit.csv',cache_rows);csvwrite(out/'coverage.csv',coverage_rows);csvwrite(out/'downstream_counts.csv',backend_rows)
    write(out/'paired_comparisons.json',paired);csvwrite(out/'success_cross_tables.csv',cross);csvwrite(out/'per_pair_change_counts.csv',changes);write(out/'cost_summary.json',time_summary);csvwrite(out/'cost_per_pair.csv',timing['records']);write(out/'cases.json',cases)
    solver_summary=dict(statuses=dict(Counter(r['status'] for r in solverrows)),primary_certified=sum(r['primary_proven_optimal'] for r in solverrows),canonical_complete=sum(r['canonical_tie_complete'] for r in solverrows),returned_D0=sum(r['returned_D0'] for r in solverrows),initial_objective_unimproved=sum(r['initial_objective_unimproved'] for r in solverrows),exceptions=sum(r['exception']!='null' for r in solverrows),solve_seconds=stats([r['solve_seconds'] for r in solverrows]),gap=stats([r['relative_gap'] for r in solverrows]))
    write(out/'solver_summary.json',solver_summary)
    write(out/'audit.json',dict(pairs=952,all_explicit_audits_passed=True,checks=auditrows,source_sha256=sha(__file__),helper_sha256=sha('reports/member_score_diagnosis_v1/summarize.py'),analysis_revision=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
                              history_D_changed=sum(not r['D0_same_history_D'] for r in cache_rows),history_G_changed=sum(not r['G0_same_history_G'] for r in cache_rows),parent_groups=len({r['parent_image_id'] for r in records}),numerical_scales={k:stats([r[k] for r in numerics]) for k in ['mean_lcm','raw_denominator_exponent','centered_denominator_bits','maximum_centered_numerator_bits']},wall_seconds=time.monotonic()-begin))
    print(json.dumps(mainrows,indent=2));print(json.dumps(solver_summary,indent=2))


if __name__=='__main__':main()

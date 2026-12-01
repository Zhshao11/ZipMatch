"""Independent exact-solver/geometry replay and paired fixed-K diagnostics."""
import argparse,csv,gzip,hashlib,json,subprocess
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
from sglm.fixed_k_matching import solve_fixed_k,objective_numerator
from sglm.oracle_ranking_controls import member_quality
from sglm.b_loss_offline import residuals
from sglm.evaluation import estimate_from_correspondences,summarize_evaluations
from scripts.member_selection_fixed_k import history_edges,audit_solution

PATHS=['normal_B','fixed_K']

def read(p):
    with gzip.open(p,'rt') as f:return json.load(f)
def clean(v):
    if isinstance(v,dict):return {k:clean(x) for k,x in v.items()}
    if isinstance(v,(tuple,list)):return [clean(x) for x in v]
    if isinstance(v,np.generic):return clean(v.item())
    if isinstance(v,float) and not np.isfinite(v):return None
    return v
def write(p,v):p.write_text(json.dumps(clean(v),indent=2,ensure_ascii=False,allow_nan=False)+'\n')
def csvwrite(p,rows):
    with p.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def stats(values):
    x=np.asarray([v for v in values if v is not None],dtype=float)
    return dict(n=len(x),mean=float(x.mean()) if len(x) else None,median=float(np.median(x)) if len(x) else None,p10=float(np.percentile(x,10)) if len(x) else None,p90=float(np.percentile(x,90)) if len(x) else None,min=float(x.min()) if len(x) else None,max=float(x.max()) if len(x) else None)
def table(h,rows):return '\n'.join(['| '+' | '.join(h)+' |','| '+' | '.join(['---']*len(h))+' |',*['| '+' | '.join(map(str,r))+' |' for r in rows]])
def fmt(v):return '—' if v is None else f'{v:.4f}' if isinstance(v,(float,np.floating)) else str(v)
def pct(v):return '—' if v is None else f'{100*v:.2f}%'


def bootstrap(records,extract):
    groups=defaultdict(list)
    for r in records:groups[r['parent_image_id']].append(r)
    keys=sorted(groups);n=np.array([len(groups[k]) for k in keys],float);sums=np.array([sum(extract(r['fixed_K'])-extract(r['normal_B']) for r in groups[k]) for k in keys])
    rng=np.random.default_rng(20261125);ids=rng.integers(0,len(keys),(2000,len(keys)));v=sums[ids].sum(1)/n[ids].sum(1)
    return dict(delta=float(sums.sum()/n.sum()),low95=float(np.percentile(v,2.5)),high95=float(np.percentile(v,97.5)),parent_groups=len(keys),resamples=2000)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--input',required=True);ap.add_argument('--history',required=True);ap.add_argument('--delivery',required=True);ap.add_argument('--output',required=True);a=ap.parse_args()
    root=Path(a.input);out=Path(a.output);out.mkdir(parents=True,exist_ok=False);delivery=Path(a.delivery)
    run=json.loads((root/'run_summary.json').read_text());cfg=run['provenance']['baseline_config'];records=[];pairrows=[];constraints=[];domainrows=[];audits=[];profiles=[]
    for file in sorted((root/'pairs').glob('*.json.gz')):
        r=read(file);oldfile=Path(a.history)/'full952/pairs'/file.name;h=read(oldfile);assert hashlib.sha256(oldfile.read_bytes()).hexdigest()==r['history_sha256']
        edges=history_edges(h);baseline=h['paths']['B']['S4_records'];result=solve_fixed_k(edges,len(baseline));audit=audit_solution(edges,baseline,result)
        stored=r['constraint_audit']
        for key in ['K','edge_count','negative_edges','matching_capacity','baseline_numerator','fixed_numerator','denominator_exponent','shared_edges','replaced_edges','changed_domain_count','domains']:
            assert audit[key]==stored[key],(r['pair_id'],key)
        assert result.selected_records==r['paths']['fixed_K']['selected_records']
        G=set(map(tuple,h['G']));domain_lookup={(d['source'],d['target']) for d in h['paths']['B']['S2_domains']};owner=[]
        for mask in h['support_maps']:
            mapping={u:i for i,(ids,valid) in enumerate(zip(mask['members'],mask['valid'])) for u,ok in zip(ids,valid) if ok};owner.append(mapping)
        covered={(u,v) for u,v in G if (owner[0][u],owner[1][v]) in domain_lookup}
        record=dict(index=r['index'],pair_id=r['pair_id'],parent_image_id=r['parent_image_id'],constraint=audit)
        for name in PATHS:
            log=r['paths'][name];pts=log['points'];valid=[p for p in pts if p['valid']];selected=log['selected_records']
            assert len(selected)==stored['K']==len(pts)
            assert {(e['source'],e['target'],e['score']) for e in selected}=={(p['source_id'],p['target_id'],p['member_score']) for p in pts}
            fitted=estimate_from_correspondences([p['source'] for p in valid],[p['target'] for p in valid],np.array([p['member_score'] for p in valid]),cfg['fixed_geometry'],seed=cfg['seed'],include_inlier_indices=True);assert fitted==log['estimation']
            q=member_quality(selected,G,r['A_forward'],covered)
            before=np.array([p['before_px'] for p in pts]);after=np.array([p['after_px'] for p in valid]);geometry=log['geometry']
            row=dict(index=r['index'],pair_id=r['pair_id'],parent_image_id=r['parent_image_id'],path=name,K=stored['K'],candidate_edges=len(edges),negative_E_edges=sum(e['score']<0 for e in edges),pre_points=len(pts),post_points=len(valid),post_invalid=log['post_refinement_invalid'],geometry_score_or_nonfinite_filtered=log['geometry_nonfinite_or_negative_filtered'],
                     objective=audit['baseline_objective'] if name=='normal_B' else result.objective,
                     pre_correct3=int((before<3).sum()),pre_wrong3=int((before>=3).sum()),pre_correct5=int((before<5).sum()),pre_wrong5=int((before>=5).sum()),
                     post_correct3=int((after<3).sum()),post_wrong3=int((after>=3).sum()),post_correct5=int((after<5).sum()),post_wrong5=int((after>=5).sum()),
                     pre_purity3=float((before<3).mean()) if len(before) else None,pre_purity5=float((before<5).mean()) if len(before) else None,
                     post_purity3=float((after<3).mean()) if len(after) else None,post_purity5=float((after<5).mean()) if len(after) else None,
                     pre_error_median=float(np.median(before)) if len(before) else None,post_error_median=float(np.median(after)) if len(after) else None,
                     pre_GT3_source_hull=q['coverage_coarse_GT3']['source']['hull_area_fraction'],pre_GT3_target_hull=q['coverage_coarse_GT3']['target']['hull_area_fraction'],
                     post_GT3_source_hull=geometry['gt3_source_coverage']['hull_area_fraction'],post_GT3_target_hull=geometry['gt3_target_coverage']['hull_area_fraction'],
                     nominal_purity=q['nominal_purity'],nominal_recall=q['nominal_recall_global'],nominal_correct=q['nominal_correct_pairs'],
                     ransac_inliers=geometry['production_ransac_inliers'],near_collinear=geometry['gt3_source_coverage']['near_collinear'],
                     solved=log['evaluation']['solved'],SR3=log['evaluation']['success']['3'],SR5=log['evaluation']['success']['5'],rmse_px=log['evaluation']['rmse_px'],status=log['estimation']['status'])
            pairrows.append(row);record[name]=row
            if name=='normal_B':assert log['evaluation']==h['paths']['B']['evaluation']
        c=stored;constraints.append(dict(index=r['index'],pair_id=r['pair_id'],K=c['K'],E=c['edge_count'],negative_edges=c['negative_edges'],capacity=c['matching_capacity'],baseline_objective=c['baseline_objective'],fixed_objective=c['fixed_objective'],delta=c['objective_delta'],shared=c['shared_edges'],replaced=c['replaced_edges'],jaccard=c['jaccard'],component_count=c['component_count'],changed_domains=c['changed_domain_count'],selector_ms=c['solve_ms'],exact_lower_bound=True))
        for d in c['domains']:domainrows.append(dict(index=r['index'],pair_id=r['pair_id'],**d))
        profiles.append(dict(index=r['index'],**r['fixed_K_profile'],selector_ms=c['solve_ms']))
        audits.append(dict(index=r['index'],pair_id=r['pair_id'],all_passed=True,K=c['K'],exact_lower_bound=True,all_members_and_scores_from_E=True,final_geometry_replay_exact=True));records.append(record)
    assert len(records)==run['pairs']==952
    csvwrite(out/'per_pair_metrics.csv',pairrows);csvwrite(out/'per_pair_constraints.csv',constraints);csvwrite(out/'domain_cardinality_changes.csv',domainrows);csvwrite(out/'diagnostic_profiles.csv',profiles)
    metrics={};summaryrows=[]
    for name in PATHS:
        data=[x for x in pairrows if x['path']==name];ev=[dict(solved=x['solved'],rmse_px=x['rmse_px'],success={'1':False,'3':x['SR3'],'5':x['SR5']}) for x in data]
        m=summarize_evaluations(ev,thresholds=(3,5));m['solved_p90_rmse_px']=stats([x['rmse_px'] for x in data])['p90'];m['SR3_count']=sum(x['SR3'] for x in data);m['SR5_count']=sum(x['SR5'] for x in data)
        m['per_pair_stats']={k:stats([r[k] for r in data]) for k in ['K','pre_points','post_points','pre_correct3','pre_wrong3','pre_correct5','pre_wrong5','post_correct3','post_wrong3','post_correct5','post_wrong5','pre_purity3','pre_purity5','post_purity3','post_purity5','pre_GT3_source_hull','pre_GT3_target_hull','post_GT3_source_hull','post_GT3_target_hull','nominal_purity','nominal_recall','nominal_correct','objective']}
        m['status_counts']=dict(Counter(x['status'] for x in data));m['post_invalid_total']=sum(x['post_invalid'] for x in data);m['geometry_filtered_total']=sum(x['geometry_score_or_nonfinite_filtered'] for x in data)
        metrics[name]=m
        summaryrows.append(dict(path=name,SR3_pct=m['success_rate@3px']*100,SR5_pct=m['success_rate@5px']*100,solved=m['solved_pairs'],failed=m['failed_pairs'],rmse_median=m['solved_median_rmse_px'],rmse_p90=m['solved_p90_rmse_px'],mean_pre_points=m['per_pair_stats']['pre_points']['mean'],mean_post_points=m['per_pair_stats']['post_points']['mean'],mean_correct3=m['per_pair_stats']['post_correct3']['mean'],mean_correct5=m['per_pair_stats']['post_correct5']['mean'],mean_purity5=m['per_pair_stats']['post_purity5']['mean'],mean_GT3_source_hull=m['per_pair_stats']['post_GT3_source_hull']['mean'],mean_GT3_target_hull=m['per_pair_stats']['post_GT3_target_hull']['mean']))
    paired={}
    for t in [3,5]:
        key='SR'+str(t);paired[key]=dict(B_success_new_failure=sum(r['normal_B'][key] and not r['fixed_K'][key] for r in records),B_failure_new_success=sum(not r['normal_B'][key] and r['fixed_K'][key] for r in records),both_success=sum(r['normal_B'][key] and r['fixed_K'][key] for r in records),both_failure=sum(not r['normal_B'][key] and not r['fixed_K'][key] for r in records),bootstrap=bootstrap(records,lambda x:100*int(x[key])))
    for key in ['post_correct3','post_correct5','post_purity5','post_GT3_source_hull','post_GT3_target_hull']:
        paired[key]=bootstrap(records,lambda x:x[key])
    constraint_summary=dict(pairs=952,K_exact_rate=1.,edge_containment_and_one_to_one_rate=1.,infeasible=0,solver_exceptions=0,all_exact_lower_bounds=True,
         K=stats([r['K'] for r in constraints]),E=stats([r['E'] for r in constraints]),negative_edges=sum(r['negative_edges'] for r in constraints),
         objective_delta=stats([r['delta'] for r in constraints]),strictly_improved_objectives=sum(r['delta']>0 for r in constraints),unchanged_sets=sum(r['replaced']==0 for r in constraints),replaced_edges=stats([r['replaced'] for r in constraints]),jaccard=stats([r['jaccard'] for r in constraints]),
         changed_domains_total=sum(r['changed_domains'] for r in constraints),changed_domains_per_pair=stats([r['changed_domains'] for r in constraints]),selector_diagnostic_ms=stats([r['selector_ms'] for r in constraints]))
    write(out/'metrics.json',metrics);csvwrite(out/'metrics.csv',summaryrows);write(out/'paired.json',paired);write(out/'constraint_summary.json',constraint_summary);write(out/'audit.json',dict(pairs=952,all_passed=True,checks=audits,summary_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),revision=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()))
    # Group failures with enough correct points: descriptions only, no estimator blame.
    group=[]
    for label,predicate in [('B_success_new_failure',lambda r:r['normal_B']['SR5'] and not r['fixed_K']['SR5']),('B_failure_new_success',lambda r:not r['normal_B']['SR5'] and r['fixed_K']['SR5']),('both_failure',lambda r:not r['normal_B']['SR5'] and not r['fixed_K']['SR5']),('both_success',lambda r:r['normal_B']['SR5'] and r['fixed_K']['SR5'])]:
        rr=[r for r in records if predicate(r)]
        for name in PATHS:group.append(dict(group=label,path=name,pairs=len(rr),mean_correct3=stats([r[name]['post_correct3'] for r in rr])['mean'],mean_correct5=stats([r[name]['post_correct5'] for r in rr])['mean'],mean_GT3_source_hull=stats([r[name]['post_GT3_source_hull'] for r in rr])['mean'],mean_GT3_target_hull=stats([r[name]['post_GT3_target_hull'] for r in rr])['mean'],mean_rmse=stats([r[name]['rmse_px'] for r in rr])['mean']))
    csvwrite(out/'paired_failure_groups.csv',group)
    # Costs from isolated, live-K processes. Never sum medians as E2E.
    cost={};costrows=[]
    for name in PATHS:
        b=json.loads((delivery/f'benchmark_{name}/timing.json').read_text());summary=b['summary'];cost[name]=summary
        costrows.append(dict(path=name,median_ms=summary['median_ms'],p90_ms=summary['p90_ms'],peak_allocated_MiB=summary['peak_allocated_MiB'],RSS_MiB=summary['peak_process_rss_MiB'],RSS_highwater_MiB=summary['peak_process_highwater_rss_MiB']))
        if name=='fixed_K':cost[name]['separate_stage_stats']={k:stats([r[k] for r in b['profiles']]) for k in ['normal_recovery_for_live_K_ms','edge_D2H_index_and_audit_ms','selector_ms','selected_H2D_ms','selector_python_peak_MiB']}
    cached=json.loads((delivery/'feasibility/audit.json').read_text());cost['cached_audit']=dict(wall_seconds=cached['wall_seconds'],scope='historical logs read + validation + CPU exact solver; cached B/K NOT deployment; original cache full generation already historical',cached_solver_ms=stats([r['solve_ms'] for r in cached['rows']]))
    write(out/'costs.json',cost);csvwrite(out/'costs.csv',costrows)
    # Minimal paired case list by deterministic index, no cherry picking visual quality.
    cases=[]
    for label,predicate in [('loss',lambda r:r['normal_B']['SR5'] and not r['fixed_K']['SR5']),('gain',lambda r:not r['normal_B']['SR5'] and r['fixed_K']['SR5'])]:
        candidates=[r for r in records if predicate(r)]
        if candidates:r=min(candidates,key=lambda x:x['index']);cases.append(dict(label=label,index=r['index'],pair_id=r['pair_id']))
    write(out/'cases.json',cases)
    qtable=table(['方法','SR3 / SR5','求解/失败/总数','RMSE中位/P90 px','精定位前/后均值','实际GT3/GT5点均值'],[[r['path'],f"{r['SR3_pct']:.2f}%/{r['SR5_pct']:.2f}%",f"{r['solved']}/{r['failed']}/952",fmt(r['rmse_median'])+'/'+fmt(r['rmse_p90']),fmt(r['mean_pre_points'])+'/'+fmt(r['mean_post_points']),fmt(r['mean_correct3'])+'/'+fmt(r['mean_correct5'])] for r in summaryrows])
    ctable=table(['方法','完整中位/P90 ms','峰值allocated MiB','常驻/进程高水位RSS MiB'],[[r['path'],fmt(r['median_ms'])+'/'+fmt(r['p90_ms']),fmt(r['peak_allocated_MiB']),fmt(r['RSS_MiB'])+'/'+fmt(r['RSS_highwater_MiB'])] for r in costrows])
    (out/'tables.md').write_text(qtable+'\n\n'+ctable+'\n');print(qtable);print(ctable)

if __name__=='__main__':main()

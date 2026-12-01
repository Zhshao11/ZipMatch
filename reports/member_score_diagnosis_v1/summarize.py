"""Stream immutable score-diagnosis logs into paired/macro/domain/edge audits."""
import argparse,csv,gzip,hashlib,json,math,subprocess,time
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
from sglm.member_score_diagnosis import diagnose_solutions,require,domain_key,set_transition
from sglm.member_score_audit import rank_edges,occupancy,gt_status
from sglm.fixed_k_matching import objective_numerator
from scripts.member_selection_fixed_k import history_edges
from sglm.evaluation import estimate_from_correspondences,summarize_evaluations

PATHS=['B','D','G','D_keep','G_keep']

def read(p):
    with gzip.open(p,'rt') as f:return json.load(f)
def clean(x):
    if isinstance(x,dict):return {k:clean(v) for k,v in x.items()}
    if isinstance(x,(tuple,list)):return [clean(v) for v in x]
    if isinstance(x,np.generic):return clean(x.item())
    if isinstance(x,float) and not np.isfinite(x):return None
    return x
def write(p,v):p.write_text(json.dumps(clean(v),indent=2,ensure_ascii=False,allow_nan=False)+'\n')
def csvwrite(p,rows):
    if not rows:return
    with p.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def stats(values):
    x=np.asarray([v for v in values if v is not None],float)
    return dict(n=len(x),mean=float(x.mean()) if len(x) else None,median=float(np.median(x)) if len(x) else None,p10=float(np.percentile(x,10)) if len(x) else None,p90=float(np.percentile(x,90)) if len(x) else None,min=float(x.min()) if len(x) else None,max=float(x.max()) if len(x) else None)
def corr(x,y):
    x=np.asarray(x,float);y=np.asarray(y,float)
    return float(np.corrcoef(x,y)[0,1]) if len(x)>1 and np.std(x)>0 and np.std(y)>0 else None


def bootstrap(records,first,second,key,scale=1):
    groups=defaultdict(list)
    for r in records:groups[r['parent_image_id']].append(r)
    group_keys=sorted(groups);n=np.array([len(groups[g]) for g in group_keys],float);sums=np.array([sum(r[first][key]-r[second][key] for r in groups[g]) for g in group_keys],float)
    rng=np.random.default_rng(20261125);ids=rng.integers(0,len(group_keys),(2000,len(group_keys)));values=sums[ids].sum(1)/n[ids].sum(1)*scale
    return dict(delta=sums.sum()/n.sum()*scale,CI95_low=np.percentile(values,2.5),CI95_high=np.percentile(values,97.5),parent_groups=len(group_keys),resamples=2000)


def compact_method(log,geometry_audit,objective,base_pairs):
    pts=[p for p in log['points'] if p['valid']];before=np.array([p['before_px'] for p in log['points']]);after=np.array([p['after_px'] for p in pts]);ev=log['evaluation'];g=log['geometry'];selected={(r['source'],r['target']) for r in log['selected_records']};union=selected|base_pairs
    row=dict(K=len(log['points']),post_points=len(pts),post_invalid=len(log['points'])-len(pts),score_filtered=sum(p['member_score']<0 or not np.isfinite(p['member_score']) for p in pts),
        correct3=int((after<3).sum()),correct5=int((after<5).sum()),wrong3=int((after>=3).sum()),wrong5=int((after>=5).sum()),
        pre_correct5=int((before<5).sum()),post_purity5=float((after<5).mean()) if len(after) else None,
        GT5_evaluable=geometry_audit['correct_GT5_evaluable'],GT_projection_invalid=len(pts)-geometry_audit['GT_projection_status_counts'].get('GT_evaluable',0),
        GT3_source_hull=g['gt3_source_coverage']['hull_area_fraction'],GT3_target_hull=g['gt3_target_coverage']['hull_area_fraction'],
        objective=objective,B_overlap=len(selected&base_pairs),B_jaccard=len(selected&base_pairs)/len(union) if union else None,
        SR3=int(ev['success']['3']),SR5=int(ev['success']['5']),solved=ev['solved'],rmse_px=ev['rmse_px'],status=log['estimation']['status'])
    for prefix in ['all','correct']:
        for side in ['source','target']:
            o=geometry_audit[prefix+'_'+side+'_occupancy'];row[prefix+'_'+side+'_occupied']=o['occupied'];row[prefix+'_'+side+'_HHI']=o['HHI'];row[prefix+'_'+side+'_entropy']=o['normalized_entropy'];row[prefix+'_'+side+'_max_fraction']=o['max_cell_fraction']
    return row


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--input',required=True);ap.add_argument('--raw-history',required=True);ap.add_argument('--fixed-history',required=True);ap.add_argument('--output',required=True);a=ap.parse_args()
    root=Path(a.input);out=Path(a.output);out.mkdir(parents=True,exist_ok=False);run=json.loads((root/'run_summary.json').read_text());cfg=run['provenance']['baseline_config'];records=[];pairrows=[];domainrows=[];tiepair=[];transpair=[];transdomain=[];audits=[];allfrontiers=[];refined_preferences=[];coverage_rows=[]
    candidate_file=gzip.open(out/'candidate_edge_ranking.csv.gz','wt',newline='');replacement_file=gzip.open(out/'replacement_edges.csv.gz','wt',newline='');cw=rw=None
    refined_disagreement=0;begin=time.monotonic()
    for file in sorted((root/'pairs').glob('*.json.gz')):
        r=read(file);hfile=Path(a.raw_history)/'full952/pairs'/file.name;gfile=Path(a.fixed_history)/'full952/pairs'/file.name;history=read(hfile);old=read(gfile)
        require(hashlib.sha256(hfile.read_bytes()).hexdigest()==r['original_history_sha256'],'Raw cache hash differs');require(hashlib.sha256(gfile.read_bytes()).hexdigest()==r['fixed_k_history_sha256'],'Fixed-K cache hash differs')
        edges=history_edges(history);baseline=old['paths']['normal_B']['selected_records'];solutions=diagnose_solutions(edges,baseline);stored=r['exact_selection_audit']
        for key in ['denominator_exponent','objective_numerators','K','D_has_multiple_primary_optima','G_has_multiple_primary_optima','G_primary_optimum_count_capped2','D_keep_overlap','G_keep_overlap']:
            require(solutions[key]==stored[key],'Tie/exact solver replay differs: '+key)
        exp=stored['denominator_exponent'];base_pairs={(e['source'],e['target']) for e in baseline};compact=dict(index=r['index'],pair_id=r['pair_id'],parent_image_id=r['parent_image_id'])
        raw_rank={(x['source'],x['target']):x for x in rank_edges(edges)};edge_lookup={(x['source'],x['target']):x for x in r['edge_audit']}
        for name in PATHS:
            log=r['paths'][name];require(log['selected_records']==solutions['solutions'][name],'Selected set replay differs: '+name)
            pts=[p for p in log['points'] if p['valid']];fit=estimate_from_correspondences([p['source'] for p in pts],[p['target'] for p in pts],np.array([p['member_score'] for p in pts]),cfg['fixed_geometry'],seed=cfg['seed'],include_inlier_indices=True)
            require(fit==log['estimation'],'Common geometry replay differs: '+name)
            require(len(log['points'])==r['K'],'Refinement entry K changed')
            row=compact_method(log,r['method_geometry_audit'][name],float(stored['objective_numerators'][name]/(1<<exp)),base_pairs);compact[name]=row;pairrows.append(dict(index=r['index'],pair_id=r['pair_id'],parent_image_id=r['parent_image_id'],path=name,**row))
            if name in ['B','G']:
                cache=old['paths']['normal_B' if name=='B' else 'fixed_K'];require(log==cache,'B/G frozen cache changed')
        for edge in r['edge_audit']:
            key=(edge['source'],edge['target']);expected=raw_rank[key]
            for k in expected:require(edge[k]==expected[k],'Original score/rank audit differs')
            posts=[p for p in edge['post_by_method'].values() if p is not None and p['valid']]
            refined_disagreement+=len({p['GT5_existing_residual_only'] for p in posts})>1
            row=dict(pair_id=r['pair_id'],parent_image_id=r['parent_image_id'],source=edge['source'],target=edge['target'],source_x=edge['source_xy'][0],source_y=edge['source_xy'][1],target_x=edge['target_xy'][0],target_y=edge['target_xy'][1],representative_source=edge['representative_source'],representative_target=edge['representative_target'],association=edge['association'],score=edge['score'],row_rank_strict=edge['row_rank_strict'],column_rank_strict=edge['column_rank_strict'],row_rank_stable=edge['row_rank_stable'],column_rank_stable=edge['column_rank_stable'],raw_local_mutual=edge['raw_local_mutual'],row_gap=edge['score_minus_row_competitor_max'],column_gap=edge['score_minus_column_competitor_max'],GT_status=edge['GT_status'],coarse_residual_px=edge['coarse_GT_residual_px'],coarse_GT5_diagnostic=edge['coarse_GT5_diagnostic'],nominal_G=edge['nominal_G_member'],**{'selected_'+k:v for k,v in edge['selected_by'].items()})
            if cw is None:cw=csv.DictWriter(candidate_file,fieldnames=list(row));cw.writeheader()
            cw.writerow(row)
        for transition,sets in r['replacements'].items():
            first,second=transition.split('->');expected=set_transition(solutions['solutions'][first],solutions['solutions'][second])
            require(all(list(map(tuple,expected[k]))==list(map(tuple,sets[k])) for k in ['common','added','removed']),'Set difference replay differs')
            for category in ['common','added','removed']:
                ee=[edge_lookup[tuple(k)] for k in sets[category]];score=[x['score'] for x in ee];coarse=[x['coarse_GT_residual_px'] for x in ee]
                after_name=second if category!='removed' else first
                post=[x['post_by_method'][after_name] for x in ee if x['post_by_method'][after_name] is not None]
                tp=dict(index=r['index'],pair_id=r['pair_id'],parent_image_id=r['parent_image_id'],transition=transition,category=category,count=len(ee),score_sum=sum(score),score_mean=float(np.mean(score)) if score else None,coarse_mean=float(np.mean(coarse)) if coarse else None,coarse_GT5_evaluable_count=sum(x['coarse_GT5_diagnostic'] is True for x in ee),post_label_method=after_name,post_evaluated=len(post),post_GT5_existing=sum(x['valid'] and x['GT5_existing_residual_only'] is True for x in post),post_GT5_evaluable=sum(x['GT5_evaluable'] is True for x in post),post_residual_mean=float(np.mean([x['after_px'] for x in post if x['valid']])) if any(x['valid'] for x in post) else None)
                transpair.append(tp)
                grouped=defaultdict(list)
                for x in ee:grouped[domain_key(x)].append(x)
                for (u,v),group in grouped.items():transdomain.append(dict(index=r['index'],pair_id=r['pair_id'],parent_image_id=r['parent_image_id'],transition=transition,category=category,source_domain=u,target_domain=v,count=len(group),score_mean=float(np.mean([x['score'] for x in group])),coarse_mean=float(np.mean([x['coarse_GT_residual_px'] for x in group])),post_GT5_existing=sum(x['post_by_method'][after_name] is not None and x['post_by_method'][after_name]['valid'] and x['post_by_method'][after_name]['GT5_existing_residual_only'] is True for x in group)))
                for x in ee:
                    p0=x['post_by_method'][first];p1=x['post_by_method'][second]
                    edge_row=dict(index=r['index'],pair_id=r['pair_id'],parent_image_id=r['parent_image_id'],transition=transition,category=category,source=x['source'],target=x['target'],source_x=x['source_xy'][0],source_y=x['source_xy'][1],target_x=x['target_xy'][0],target_y=x['target_xy'][1],source_domain=x['representative_source'],target_domain=x['representative_target'],association=x['association'],score=x['score'],row_rank_strict=x['row_rank_strict'],column_rank_strict=x['column_rank_strict'],row_rank_stable=x['row_rank_stable'],column_rank_stable=x['column_rank_stable'],raw_local_mutual=x['raw_local_mutual'],row_competitor_gap=x['score_minus_row_competitor_max'],column_competitor_gap=x['score_minus_column_competitor_max'],GT_status=x['GT_status'],coarse_residual_px=x['coarse_GT_residual_px'],coarse_GT5_diagnostic=x['coarse_GT5_diagnostic'],before_refined_residual_px=p0['after_px'] if p0 else None,before_refined_valid=p0['valid'] if p0 else None,before_GT5_existing=p0['GT5_existing_residual_only'] if p0 else None,before_GT5_evaluable=p0['GT5_evaluable'] if p0 else None,after_refined_residual_px=p1['after_px'] if p1 else None,after_refined_valid=p1['valid'] if p1 else None,after_GT5_existing=p1['GT5_existing_residual_only'] if p1 else None,after_GT5_evaluable=p1['GT5_evaluable'] if p1 else None)
                    if rw is None:rw=csv.DictWriter(replacement_file,fieldnames=list(edge_row));rw.writeheader()
                    rw.writerow(edge_row)
        # Actual selected-edge refined labels, not labels imputed to all candidates.
        for first,second in [('B','D'),('B','D_keep'),('D','G'),('D_keep','G_keep')]:
            difference=set_transition(solutions['solutions'][first],solutions['solutions'][second])
            added=[edge_lookup[tuple(x)] for x in difference['added']];removed=[edge_lookup[tuple(x)] for x in difference['removed']]
            all_domains=sorted({domain_key(x) for x in added+removed})
            for d in all_domains:
                wrong=[x for x in added if domain_key(x)==d and x['post_by_method'][second] is not None and x['post_by_method'][second]['valid'] and x['post_by_method'][second]['GT5_evaluable'] is False]
                good=[x for x in removed if domain_key(x)==d and x['post_by_method'][first] is not None and x['post_by_method'][first]['valid'] and x['post_by_method'][first]['GT5_evaluable'] is True]
                refined_preferences.append(dict(index=r['index'],pair_id=r['pair_id'],parent_image_id=r['parent_image_id'],transition=first+'->'+second,source_domain=d[0],target_domain=d[1],added_refined_wrong=len(wrong),removed_refined_correct=len(good),comparisons=len(wrong)*len(good),wrong_strict_higher=sum(x['score']>y['score'] for x in wrong for y in good),wrong_equal=sum(x['score']==y['score'] for x in wrong for y in good),wrong_lower=sum(x['score']<y['score'] for x in wrong for y in good),strict_same_row=sum(x['score']>y['score'] and x['source']==y['source'] for x in wrong for y in good),strict_same_column=sum(x['score']>y['score'] and x['target']==y['target'] for x in wrong for y in good)))
        # Both sides/all vs actual correct spatial coverage at the existing grid.
        from sglm.diagnostics import coverage
        for name in PATHS:
            points=[x for x in r['paths'][name]['points'] if x['valid']]
            for subset,pp in [('all',points),('correct_GT5',[x for x in points if x['after_px']<5]),('correct_GT5_evaluable',[x for x in points if x['after_px']<5 and gt_status(x['source'],r['A_forward'],history)[0]=='GT_evaluable'])]:
                for side,key in [('source','source'),('target','target')]:
                    xy=[x[key] for x in pp];cov=coverage(xy);occ=occupancy(xy)
                    coverage_rows.append(dict(index=r['index'],pair_id=r['pair_id'],parent_image_id=r['parent_image_id'],path=name,subset=subset,side=side,count=cov['count'],hull_area_fraction=cov['hull_area_fraction'],grid_occupied=occ['occupied'],HHI=occ['HHI'],normalized_entropy=occ['normalized_entropy'],max_cell_fraction=occ['max_cell_fraction'],near_collinear=cov['near_collinear']))
        domains=r['domain_audit'];tie=dict(index=r['index'],pair_id=r['pair_id'],parent_image_id=r['parent_image_id'],domains=len(domains),edges=len(r['edge_audit']),repeated_score_excess=sum(d['repeated_score_excess'] for d in domains),edges_in_tied_score_groups=sum(d['edges_in_tied_score_groups'] for d in domains),row_max_ties=sum(d['row_max_ties'] for d in domains),row_count=sum(d['row_count'] for d in domains),column_max_ties=sum(d['column_max_ties'] for d in domains),column_count=sum(d['column_count'] for d in domains),B_optimal_fixed_k_domains=sum(d['B_optimal_at_fixed_domain_k'] for d in domains),D_strict_improve_domains=sum(d['D_primary_numerator']>d['B_primary_numerator'] for d in domains),D_same_objective_domains=sum(d['D_primary_numerator']==d['B_primary_numerator'] for d in domains),D_multiple=stored['D_has_multiple_primary_optima'],G_multiple=stored['G_has_multiple_primary_optima'],G_keep_overlap=stored['G_keep_overlap'],D_keep_overlap=stored['D_keep_overlap'],D_canonical_overlap=compact['D']['B_overlap'],G_canonical_overlap=compact['G']['B_overlap'])
        tiepair.append(tie)
        for d in domains:
            row=dict(index=r['index'],pair_id=r['pair_id'],parent_image_id=r['parent_image_id'],source_domain=d['source'],target_domain=d['target'],edge_count=d['edge_count'],source_count=d['source_count'],target_count=d['target_count'],score_mean=d['score_mean'],score_max=d['score_max'],score_min=d['score_min'],denominator_exponent=exp,source_anchor_x=d['source_anchor'][0],source_anchor_y=d['source_anchor'][1],target_anchor_x=d['target_anchor'][0],target_anchor_y=d['target_anchor'][1],B_primary=d['B_primary_numerator']/(1<<exp),D_primary=d['D_primary_numerator']/(1<<exp),B_fixed_k_optimal=d['B_optimal_at_fixed_domain_k'],B=d['B_count'],D=d['D_count'],G=d['G_count'],D_keep=d['D_keep_count'],G_keep=d['G_keep_count'],G_delta_k=d['G_count']-d['B_count'],coarse_good=d['coarse_good_count'],coarse_bad=d['coarse_bad_count'],coarse_good_bad_comparisons=d['coarse_good_bad_comparisons'],coarse_wrong_strict_higher_pairs=d['coarse_wrong_strict_higher_pairs'],coarse_wrong_equal_pairs=d['coarse_wrong_equal_pairs'],coarse_wrong_strict_higher_same_row_pairs=d['coarse_wrong_strict_higher_same_row_pairs'],coarse_wrong_strict_higher_same_column_pairs=d['coarse_wrong_strict_higher_same_column_pairs'])
            for name in PATHS:
                q=d[name+'_quality']
                for k in ['selected','valid','GT5_existing','GT3_existing','GT5_evaluable','mean_coarse_residual','mean_refined_residual']:row[name+'_'+k]=q[k]
            domainrows.append(row)
            for k,front in d['frontiers'].items():allfrontiers.append(dict(index=r['index'],pair_id=r['pair_id'],source_domain=d['source'],target_domain=d['target'],k=int(k),objective_numerator=front['objective_numerator'],denominator_exponent=exp,objective=front['objective_numerator']/(1<<exp),optimum_count=front['optimum_count'],unique=front['unique'],maximum_B_overlap=front['maximum_B_overlap'],keep_optimum_count=front['keep_optimum_count'],marginal=d['marginal_numerators'].get(k)/(1<<exp) if k in d['marginal_numerators'] else None))
        records.append(compact);audits.append(dict(index=r['index'],pair_id=r['pair_id'],all_passed=True,objective_order_exact=True,keep_primary_unchanged=True,domain_independent=True,all_K_and_one_to_one=True,cache_protocol_verified=True))
        if len(records)%100==0:print('summarized',len(records),'seconds',time.monotonic()-begin,flush=True)
    candidate_file.close();replacement_file.close();require(len(records)==run['pairs'],'Incomplete pair logs')
    csvwrite(out/'refined_strict_preferences.csv',refined_preferences);csvwrite(out/'per_pair_spatial_coverage.csv',coverage_rows);csvwrite(out/'per_pair_main.csv',pairrows);csvwrite(out/'per_pair_ties.csv',tiepair);csvwrite(out/'per_domain.csv',domainrows);csvwrite(out/'domain_frontiers.csv',allfrontiers);csvwrite(out/'replacement_per_pair.csv',transpair);csvwrite(out/'replacement_per_domain.csv',transdomain)
    metrics={};summaryrows=[]
    for name in PATHS:
        rr=[r[name] for r in records];ev=[dict(solved=r['solved'],rmse_px=r['rmse_px'],success={'3':bool(r['SR3']),'5':bool(r['SR5'])}) for r in rr]
        m=summarize_evaluations(ev,thresholds=(3,5));m.update(SR3_count=sum(r['SR3'] for r in rr),SR5_count=sum(r['SR5'] for r in rr),solved_p90_rmse_px=stats([r['rmse_px'] for r in rr])['p90'],per_pair_stats={k:stats([r[k] for r in rr]) for k in rr[0] if k not in ['status','solved']},status_counts=dict(Counter(r['status'] for r in rr)))
        for k in ['all_source_occupied','all_target_occupied','correct_source_occupied','correct_target_occupied','all_source_HHI','all_target_HHI','correct_source_HHI','correct_target_HHI']:m[k]=stats([r[k] for r in rr])
        metrics[name]=m;summaryrows.append(dict(path=name,SR3_pct=m['success_rate@3px']*100,SR5_pct=m['success_rate@5px']*100,solved=m['solved_pairs'],failed=m['failed_pairs'],median_RMSE=m['solved_median_rmse_px'],p90_RMSE=m['solved_p90_rmse_px'],mean_correct5=m['per_pair_stats']['correct5']['mean'],mean_GT5_evaluable=m['per_pair_stats']['GT5_evaluable']['mean'],mean_K=m['per_pair_stats']['K']['mean'],mean_post=m['per_pair_stats']['post_points']['mean'],mean_objective=m['per_pair_stats']['objective']['mean'],mean_overlap_B=m['per_pair_stats']['B_overlap']['mean'],mean_Jaccard_B=m['per_pair_stats']['B_jaccard']['mean'],mean_GT3_source_hull=m['per_pair_stats']['GT3_source_hull']['mean'],mean_GT3_target_hull=m['per_pair_stats']['GT3_target_hull']['mean'],mean_correct_source_occupied=m['correct_source_occupied']['mean'],mean_correct_target_occupied=m['correct_target_occupied']['mean']))
    write(out/'metrics.json',metrics);csvwrite(out/'main_table.csv',summaryrows)
    paired={};crossrows=[]
    for first,second in [('D','B'),('G','B'),('G','D'),('D_keep','D'),('G_keep','G')]:
        key=first+'-'+second;paired[key]={}
        for metric,scale in [('SR3',100),('SR5',100),('correct5',1),('GT3_source_hull',1),('GT3_target_hull',1),('correct_source_HHI',1),('correct_target_HHI',1)]:
            # HHI can be undefined for empty correct sets; report unpaired distribution,
            # never fill empty concentration with zero for a paired interval.
            if any(r[first][metric] is None or r[second][metric] is None for r in records):continue
            paired[key][metric]=bootstrap(records,first,second,metric,scale)
        for t in [3,5]:
            k='SR'+str(t)
            for a0,b0 in [(1,1),(1,0),(0,1),(0,0)]:
                group=[r for r in records if r[first][k]==a0 and r[second][k]==b0]
                crossrows.append(dict(comparison=key,threshold=t,first_success=a0,second_success=b0,pairs=len(group),first_correct5=stats([r[first]['correct5'] for r in group])['mean'],second_correct5=stats([r[second]['correct5'] for r in group])['mean'],first_GT3_source_hull=stats([r[first]['GT3_source_hull'] for r in group])['mean'],second_GT3_source_hull=stats([r[second]['GT3_source_hull'] for r in group])['mean']))
    write(out/'paired_comparisons.json',paired);csvwrite(out/'success_cross_tables.csv',crossrows)
    tiedomain=sum(not f['unique'] for f in allfrontiers);feasible=len(allfrontiers)
    tie_summary=dict(pairs=len(records),domains=len(domainrows),edges=sum(r['edges'] for r in tiepair),repeated_score_excess=sum(r['repeated_score_excess'] for r in tiepair),edges_in_tied_score_groups=sum(r['edges_in_tied_score_groups'] for r in tiepair),row_max_ties=sum(r['row_max_ties'] for r in tiepair),rows=sum(r['row_count'] for r in tiepair),column_max_ties=sum(r['column_max_ties'] for r in tiepair),columns=sum(r['column_count'] for r in tiepair),domain_cardinality_frontiers=feasible,multiple_optimum_frontiers=tiedomain,B_optimal_fixed_k_domains=sum(r['B_optimal_fixed_k_domains'] for r in tiepair),D_strict_improve_domains=sum(r['D_strict_improve_domains'] for r in tiepair),D_same_objective_domains=sum(r['D_same_objective_domains'] for r in tiepair),D_multiple_optima_pairs=sum(r['D_multiple'] for r in tiepair),G_multiple_optima_pairs=sum(r['G_multiple'] for r in tiepair),D_keep_increased_B_overlap_pairs=sum(r['D_keep_overlap']>r['D_canonical_overlap'] for r in tiepair),G_keep_increased_B_overlap_pairs=sum(r['G_keep_overlap']>r['G_canonical_overlap'] for r in tiepair),per_pair_distributions={k:stats([r[k] for r in tiepair]) for k in ['repeated_score_excess','edges','D_strict_improve_domains','D_same_objective_domains']})
    write(out/'tie_summary.json',tie_summary)
    # Coarse-only full-candidate strict preferences, explicitly not refined labels.
    eligible=[d for d in domainrows if d['coarse_good'] and d['coarse_bad']];within_summary=dict(coarse_good_bad_domains=len(eligible),domains_with_wrong_strict_higher=sum(d['coarse_wrong_strict_higher_pairs']>0 for d in eligible),domains_with_same_row_wrong_strict_higher=sum(d['coarse_wrong_strict_higher_same_row_pairs']>0 for d in eligible),domains_with_same_column_wrong_strict_higher=sum(d['coarse_wrong_strict_higher_same_column_pairs']>0 for d in eligible),coarse_good_bad_comparisons=sum(d['coarse_good_bad_comparisons'] for d in eligible),wrong_strict_higher_comparisons=sum(d['coarse_wrong_strict_higher_pairs'] for d in eligible),wrong_equal_comparisons=sum(d['coarse_wrong_equal_pairs'] for d in eligible),per_pair_mixed_domains=stats([sum(bool(d['index']==r['index'] and d['coarse_good'] and d['coarse_bad']) for d in domainrows) for r in records]),refined_label_disagreement_on_same_edge_across_methods=refined_disagreement)
    within_summary['actual_refined_replacement_preferences']={t:dict(eligible_domains=sum(v['comparisons']>0 for v in refined_preferences if v['transition']==t),domains_with_strict_wrong_higher=sum(v['wrong_strict_higher']>0 for v in refined_preferences if v['transition']==t),comparisons=sum(v['comparisons'] for v in refined_preferences if v['transition']==t),strict_wrong_higher=sum(v['wrong_strict_higher'] for v in refined_preferences if v['transition']==t),equal_wrong=sum(v['wrong_equal'] for v in refined_preferences if v['transition']==t),lower_wrong=sum(v['wrong_lower'] for v in refined_preferences if v['transition']==t),pairs_with_strict_wrong_higher=len({v['index'] for v in refined_preferences if v['transition']==t and v['wrong_strict_higher']>0})) for t in ['B->D','B->D_keep','D->G','D_keep->G_keep']}
    write(out/'within_domain_score_evidence.json',within_summary)
    # Domain allocation correlations and strata; correlations do not prove calibration.
    allocations=[];corrs=[]
    for r in records:
        dd=[d for d in domainrows if d['index']==r['index']]
        corrs.append(dict(index=r['index'],pair_id=r['pair_id'],score_mean_vs_G_delta=corr([d['score_mean'] for d in dd],[d['G_delta_k'] for d in dd]),score_max_vs_G_delta=corr([d['score_max'] for d in dd],[d['G_delta_k'] for d in dd]),G_delta_vs_correct5_delta=corr([d['G_delta_k'] for d in dd],[d['G_GT5_existing']-d['B_GT5_existing'] for d in dd])))
        for category,test in [('gain',lambda x:x>0),('same',lambda x:x==0),('loss',lambda x:x<0)]:
            part=[d for d in dd if test(d['G_delta_k'])]
            allocations.append(dict(index=r['index'],pair_id=r['pair_id'],category=category,domains=len(part),mean_score=stats([d['score_mean'] for d in part])['mean'],mean_max_score=stats([d['score_max'] for d in part])['mean'],B_points=sum(d['B'] for d in part),G_points=sum(d['G'] for d in part),B_GT5=sum(d['B_GT5_existing'] for d in part),G_GT5=sum(d['G_GT5_existing'] for d in part),B_GT3=sum(d['B_GT3_existing'] for d in part),G_GT3=sum(d['G_GT3_existing'] for d in part)))
        for name in PATHS:
            rr=r[name];rr['active_domains']=sum(d[name]>0 for d in dd);rr['correct_domains']=sum(d[name+'_GT5_existing']>0 for d in dd)
    csvwrite(out/'domain_allocation_per_pair.csv',allocations);csvwrite(out/'domain_score_correlations.csv',corrs)
    write(out/'allocation_summary.json',dict(domain_cardinality_hist={name:dict(Counter(d[name] for d in domainrows)) for name in PATHS},strata={cat:dict(domains=sum(d['domains'] for d in allocations if d['category']==cat),B_points=sum(d['B_points'] for d in allocations if d['category']==cat),G_points=sum(d['G_points'] for d in allocations if d['category']==cat),B_GT5=sum(d['B_GT5'] for d in allocations if d['category']==cat),G_GT5=sum(d['G_GT5'] for d in allocations if d['category']==cat),per_pair_score_mean=stats([d['mean_score'] for d in allocations if d['category']==cat])) for cat in ['gain','same','loss']},correlations={k:stats([r[k] for r in corrs]) for k in ['score_mean_vs_G_delta','score_max_vs_G_delta','G_delta_vs_correct5_delta']},active_domains={name:stats([r[name]['active_domains'] for r in records]) for name in PATHS},correct_domains={name:stats([r[name]['correct_domains'] for r in records]) for name in PATHS}))
    # Replacement summaries use separate added/removed sets, no arbitrary pairing.
    replacement_summary={}
    for transition in ['B->D','B->G','D->G']:
        replacement_summary[transition]={}
        for category in ['common','added','removed']:
            tt=[x for x in transpair if x['transition']==transition and x['category']==category];n=sum(x['count'] for x in tt)
            replacement_summary[transition][category]=dict(edges=n,score_mean_edge_weighted=sum(x['score_sum'] for x in tt)/n if n else None,coarse_mean_edge_weighted=sum(x['coarse_mean']*x['count'] for x in tt if x['coarse_mean'] is not None)/n if n else None,post_GT5_existing=sum(x['post_GT5_existing'] for x in tt),post_GT5_evaluable=sum(x['post_GT5_evaluable'] for x in tt),post_residual_mean_edge_weighted=sum(x['post_residual_mean']*x['post_evaluated'] for x in tt if x['post_residual_mean'] is not None)/sum(x['post_evaluated'] for x in tt) if sum(x['post_evaluated'] for x in tt) else None,per_pair_edge_counts=stats([x['count'] for x in tt]),per_pair_score_mean=stats([x['score_mean'] for x in tt]),per_pair_post_residual_mean=stats([x['post_residual_mean'] for x in tt]))
    write(out/'replacement_summary.json',replacement_summary)
    # Representative plots selected by declared deterministic conditions.
    cases=[];used=set()
    choices=[('degradation',lambda r:r['B']['SR5'] and not r['G']['SR5']),('improvement',lambda r:not r['B']['SR5'] and r['G']['SR5']),('tie_effect',lambda r:r['G']['SR5']!=r['G_keep']['SR5'] or r['D']['SR5']!=r['D_keep']['SR5']),('little_change',lambda r:r['B']['SR5']==r['D']['SR5']==r['G']['SR5'] and all(r[n]['rmse_px'] is not None for n in ['B','D','G']) and max(abs(r['B']['rmse_px']-r['D']['rmse_px']),abs(r['B']['rmse_px']-r['G']['rmse_px']))<.5)]
    for label,test in choices:
        candidates=[r for r in records if r['index'] not in used and test(r)]
        if not candidates and label=='tie_effect':candidates=[r for r in records if r['index'] not in used and (r['G']['B_overlap']!=r['G_keep']['B_overlap'] or r['D']['B_overlap']!=r['D_keep']['B_overlap'])]
        if candidates:r=min(candidates,key=lambda x:x['index']);used.add(r['index']);cases.append(dict(label=label,index=r['index'],pair_id=r['pair_id']))
    write(out/'cases.json',cases)
    write(out/'audit.json',dict(pairs=len(records),all_explicit_audits_passed=True,checks=audits,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),analysis_revision=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),production_timing=False,diagnostic_wall_seconds=time.monotonic()-begin))
    print(json.dumps({n:{'SR5':metrics[n]['success_rate@5px'],'correct5_mean':metrics[n]['per_pair_stats']['correct5']['mean']} for n in PATHS},indent=2));print('ties',tie_summary)

if __name__=='__main__':main()

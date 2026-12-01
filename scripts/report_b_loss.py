"""Offline re-audit and summarize stage logs; no model, features or image access."""
import argparse,csv,gzip,json,hashlib,subprocess,sys
from pathlib import Path
from collections import Counter,defaultdict
from types import SimpleNamespace
import numpy as np
import torch
from sglm.b_loss_diagnosis import pair_set,stage_sets,stage_counts,filter_records,ratio
from sglm.b_loss_offline import residuals,greedy_member_diagnosis,greedy_candidate_diagnosis,domain_correspondences,refinement_stats
from sglm.evaluation import estimate_from_correspondences,summarize_evaluations

PATHS=['A1','B','B_diag_member_selection','B_diag_candidate_selection','B_diag_candidate_and_member']

def clean(x):
    if isinstance(x,dict):return {k:clean(v) for k,v in x.items()}
    if isinstance(x,(tuple,list)):return [clean(v) for v in x]
    if isinstance(x,np.generic):return clean(x.item())
    if isinstance(x,float) and not np.isfinite(x):return None
    return x

def write(path,value):Path(path).write_text(json.dumps(clean(value),indent=2,ensure_ascii=False,allow_nan=False)+'\n')
def csvwrite(path,rows):
    if not rows:return
    with Path(path).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def stats(x):
    x=np.asarray([v for v in x if v is not None],float)
    return dict(n=len(x),mean=float(x.mean()) if len(x) else None,median=float(np.median(x)) if len(x) else None,p10=float(np.percentile(x,10)) if len(x) else None,p90=float(np.percentile(x,90)) if len(x) else None)
def table(headers,rows):return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |',*['| '+' | '.join(map(str,r))+' |' for r in rows]])
def f(x):return '—' if x is None else f'{x:.4f}' if isinstance(x,(float,np.floating)) else str(x)

def verify_log(r,cfg):
    G=set(map(tuple,r['G']));matrix=np.asarray(r['A_forward'],np.float32)
    owners=[]
    for m in r['support_maps']:
        owner=np.full(1024,-1,dtype=int)
        for i,(ids,mask) in enumerate(zip(m['members'],m['valid'])):
            assert sum(mask)==m['sizes'][i]<=4
            for member,valid in zip(ids,mask):
                if valid:assert owner[member]==-1;owner[member]=i
        assert set(np.where(owner>=0)[0])==set(np.where(m['original_valid'])[0])
        owners.append(owner)
    xy=np.stack([np.arange(1024)%32,np.arange(1024)//32],-1)*8+3.5;projected=xy@matrix[:,:2].T+matrix[:,2]
    expected=set();excluded=Counter()
    for u,p in enumerate(projected):
        if not r['support_maps'][0]['original_valid'][u]:excluded['source_invalid']+=1;continue
        if not np.isfinite(p).all():excluded['nonfinite_ambiguous']+=1;continue
        if (p<0).any() or (p>255).any():excluded['outside_fov']+=1;continue
        cells=np.floor((p+.5)/8).astype(int)
        if (cells<0).any() or (cells>=32).any():excluded['outside_quantized_grid']+=1;continue
        v=int(cells[1]*32+cells[0])
        if not r['support_maps'][1]['original_valid'][v]:excluded['target_invalid']+=1;continue
        expected.add((u,v))
    assert G==expected
    for key,value in excluded.items():assert value==r['G_exclusions'][key]
    normal=r['paths']['B'];S1={(d['source'],d['target']) for d in normal['S1_domains']};S2={(d['source'],d['target']) for d in normal['S2_domains']}
    sets,unexpected=stage_sets(G,owners,S1,S2,pair_set(normal['S3_records']),pair_set(normal['S4_records']))
    assert not any(unexpected.values())
    computed=stage_counts(sets)
    for k in ['G','H1','H2','H3','H4','end_to_end','conditional','unique_losses']:assert computed[k]==normal['stage_counts'][k],k
    edges=normal['member_comparison_edges'];mutual=[e for e in edges if e['row_rank']==1 and e['column_rank']==1 and np.isfinite(e['score'])]
    assert pair_set(mutual)==pair_set(normal['S3_records'])
    filtered=filter_records(normal['S3_records'],1024,1024)
    assert filtered['final']==normal['S4_records']
    domain_G=domain_correspondences(G,owners)
    actual=normal['recovery_counts'];cap=actual['enter_refinement'];n_domains=len(normal['S2_domains']);cost=actual['actual_local_correlation_elements']
    for name,aux in r['gt_assisted'].items():
        audit=aux['budget_audit'];assert audit['domains']<=n_domains and audit['comparisons']<=cost and audit['refinement_points']<=cap
        assert len(aux['candidates'])==audit['domains'] and len(aux['selected_records'])==audit['refinement_points']
        assert len(aux['member_comparison_edges'])==audit['comparisons']
        assert len({d['source'] for d in aux['candidates']})==len(aux['candidates'])==len({d['target'] for d in aux['candidates']})
        if name=='B_diag_member_selection':assert aux['candidates']==normal['S2_domains']
        else:
            fake_packs=[SimpleNamespace(sizes=torch.tensor([m['sizes']])) for m in r['support_maps']]
            greedy,_=greedy_candidate_diagnosis(domain_G,fake_packs,matrix,n_domains,cost)
            assert set(greedy)=={(d['source'],d['target']) for d in aux['candidates']}
        if name in ['B_diag_member_selection','B_diag_candidate_and_member']:
            chosen=greedy_member_diagnosis(aux['member_comparison_edges'],matrix,cap)
            assert chosen==aux['selected_records']
    for name,p in {**r['paths'],**r['gt_assisted']}.items():
        pts=p['points'];source=[x['source'] for x in pts];target=[x['target'] for x in pts];coarse=[x['coarse_target'] for x in pts]
        before=residuals(source,coarse,matrix);after=residuals(source,target,matrix)
        assert np.allclose(before,[x['before_px'] for x in pts],atol=1e-10,rtol=0)
        assert np.allclose(after,[x['after_px'] for x in pts],atol=1e-10,rtol=0)
        valid=[x for x in pts if x['valid']]
        fit=estimate_from_correspondences([x['source'] for x in valid],[x['target'] for x in valid],np.array([x['member_score'] for x in valid]),cfg['fixed_geometry'],seed=cfg['seed'],include_inlier_indices=True)
        assert fit==p['estimation'],(r['pair_id'],name,'geometry offline replay')
    return sets


def aggregate_stage(records):
    total={k:sum(r['paths']['B']['stage_counts'][k] for r in records) for k in ['G','H1','H2','H3','H4','H5']}
    total['end_to_end']=[ratio(total[k],total['G']) for k in ['H1','H2','H3','H4']]
    total['conditional']=[ratio(total[b],total[a]) for a,b in [('H1','H2'),('H2','H3'),('H3','H4')]]
    total['unique_losses']=[total[a]-total[b] for a,b in [('G','H1'),('H1','H2'),('H2','H3'),('H3','H4')]]
    total['per_pair_distributions']={k:stats([r['paths']['B']['stage_counts'][k] for r in records]) for k in ['G','H1','H2','H3','H4']}
    total['per_pair_coverage_distributions']={k:stats([ratio(r['paths']['B']['stage_counts'][k],r['paths']['B']['stage_counts']['G']) for r in records]) for k in ['H1','H2','H3','H4']}
    total['per_pair_conditional_distributions']={f'H{i+2}/H{i+1}':stats([r['paths']['B']['stage_counts']['conditional'][i] for r in records]) for i in range(3)}
    return total


def group_name(r,t):
    a,b=[r['paths'][k]['evaluation']['success'][str(t)] for k in ['A1','B']]
    return ('A1_success' if a else 'A1_failure')+'__'+('B_success' if b else 'B_failure')


def bootstrap_delta(records,name,t,resamples=2000,seed=20261125):
    groups=defaultdict(list)
    for r in records:groups[r['parent_image_id']].append(r)
    assert None not in groups
    keys=sorted(groups);n=np.array([len(groups[g]) for g in keys],float)
    sums=np.array([sum(int(r['all_paths'][name]['evaluation']['success'][str(t)])-int(r['paths']['B']['evaluation']['success'][str(t)]) for r in groups[g]) for g in keys],float)
    rng=np.random.default_rng(seed);indices=rng.integers(0,len(keys),(resamples,len(keys)))
    values=sums[indices].sum(1)/n[indices].sum(1)*100
    return dict(delta_percentage_points=float(sums.sum()/n.sum()*100),CI95_low=float(np.percentile(values,2.5)),CI95_high=float(np.percentile(values,97.5)),parent_groups=len(keys),resamples=resamples,method='paired cluster bootstrap by verified distributed 512 parent; not original satellite scene')


def summarize_refinement(records,name):
    pts=[p for r in records for p in r['all_paths'][name]['points']]
    return refinement_stats([p['before_px'] for p in pts],[p['after_px'] for p in pts],[p['valid'] for p in pts],[p['nominal_correct'] for p in pts])


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--input',required=True);ap.add_argument('--output',required=True)
    a=ap.parse_args();root=Path(a.input);out=Path(a.output);out.mkdir(parents=True,exist_ok=False)
    summary=json.loads((root/'run_summary.json').read_text());cfg=summary['provenance']['baseline_config'];resamples=summary['provenance']['config']['bootstrap_resamples']
    write(out/'analysis_provenance.json',dict(analysis_revision=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),source_sha256={p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in ['scripts/report_b_loss.py','sglm/b_loss_diagnosis.py','sglm/b_loss_offline.py']},input_provenance=summary['provenance'],command=sys.argv,log_geometry_replay_tolerance=0,residual_tolerance_px=1e-10))
    records=[];start_hash=hashlib.sha256();audit=[];pair_rows=[];budget_rows=[];mechanism_bins=defaultdict(list);mechanism_pair_bins=defaultdict(list)
    for file in sorted((root/'pairs').glob('*.json.gz')):
        with gzip.open(file,'rt') as f0:r=json.load(f0)
        start_hash.update(hashlib.sha256(file.read_bytes()).digest())
        sets=verify_log(r,cfg)
        r['all_paths']={**r['paths'],**r['gt_assisted']}
        sc=r['paths']['B']['stage_counts'];b=r['paths']['B'];a1=r['paths']['A1']
        for t in [3,5]:
            usable=r['A1_usable'][str(t)]
            # Residual audit independent of nominal G, identity tracking by original IDs.
            normal_points={(p['source_id'],p['target_id']):p for p in b['points']}
            for row in usable:
                assert row['A1_after_px']<t
                if row['retained_in_B']:
                    br=normal_points.get((row['source'],row['target']))
                    if br:assert row['B_before_px']==br['before_px'] and row['B_after_px']==br['after_px']
        for name,p in r['all_paths'].items():
            e=p['evaluation'];g=p['geometry'];valid=[x for x in p['points'] if x['valid']]
            pair_rows.append(dict(index=r['index'],pair_id=r['pair_id'],parent_image_id=r['parent_image_id'],path=name,gt_assisted=p['gt_assisted'],solved=e['solved'],rmse_px=e['rmse_px'],SR3=e['success']['3'],SR5=e['success']['5'],points=len(valid),gt3_inliers=g['gt_residual_inliers3'],gt5_inliers=g['gt_residual_inliers5'],ransac_inliers=g['production_ransac_inliers'],gt3_hull=g['gt3_source_coverage']['hull_area_fraction'],all_source_hull=g['source_coverage']['hull_area_fraction'],G=sc['G'],H1=sc['H1'] if name=='B' else None,H2=sc['H2'] if name=='B' else p.get('nominal',{}).get('H2'),H3=sc['H3'] if name=='B' else None,H4=sc['H4'] if name=='B' else p.get('nominal',{}).get('H4')))
            if name in r['gt_assisted']:budget_rows.append(dict(index=r['index'],pair_id=r['pair_id'],path=name,**{k:v for k,v in p['budget_audit'].items() if k!='candidate_selection'}))
        local_bins=defaultdict(list)
        for m in r['mechanism_members']:
            co=m['source_coherence'];dist=m['target_bucket_boundary_distance_px'];fan=m['source_domain_target_count'];rank=m['local_correct_target_rank']
            features={'source_coherence':'undefined' if co is None else '<0.5' if co<.5 else '0.5-0.75' if co<.75 else '0.75-0.9' if co<.9 else '>=0.9',
                      'target_boundary_distance_px':'<1' if dist<1 else '1-2' if dist<2 else '2-4' if dist<4 else '4-8',
                      'source_valid_members':str(m['source_size']),'target_valid_members':str(m['target_size']),
                      'source_target_domain_fanout':str(fan) if fan<4 else '4+',
                      'local_correct_target_rank':str(rank),
                      'rotation_magnitude_deg':'<2' if abs(r['transform_parameters']['rotation_deg'])<2 else '2-5' if abs(r['transform_parameters']['rotation_deg'])<5 else '>=5',
                      'scale_deviation':'<0.05' if abs(r['transform_parameters']['uniform_scale']-1)<.05 else '0.05-0.1' if abs(r['transform_parameters']['uniform_scale']-1)<.1 else '>=0.1',
                      'translation_norm_px':'<8' if np.linalg.norm(r['transform_parameters']['translation_px'])<8 else '8-16' if np.linalg.norm(r['transform_parameters']['translation_px'])<16 else '>=16'}
            for key,value in features.items():local_bins[(key,value)].append(m)
        for key,members in local_bins.items():
            entry=dict(pair_id=r['pair_id'],G=len(members),H1=sum(m['H'][0] for m in members),H2=sum(m['H'][1] for m in members),H3=sum(m['H'][2] for m in members),H4=sum(m['H'][3] for m in members))
            mechanism_pair_bins[key].append(entry)
        audit.append(dict(index=r['index'],pair_id=r['pair_id'],sets_nested=True,history_counts_exact=True,local_replay_exact=True,budget_pass=True,all_geometry_replay_exact=True))
        records.append(r)
    assert len(records)==summary['pairs']
    stage=aggregate_stage(records);write(out/'stage_summary.json',stage)
    csvwrite(out/'per_pair_metrics.csv',pair_rows);csvwrite(out/'auxiliary_budget_audit.csv',budget_rows);write(out/'audit.json',dict(pairs=len(records),all_passed=True,input_log_digest=start_hash.hexdigest(),checks=audit))
    cross={};group_summary={};paired_groups=[]
    for t in [3,5]:
        names=['A1_success__B_success','A1_success__B_failure','A1_failure__B_success','A1_failure__B_failure']
        groups={name:[r for r in records if group_name(r,t)==name] for name in names}
        cross[str(t)]={name:len(rows) for name,rows in groups.items()}
        for name,rows in groups.items():
            if not rows:continue
            st=aggregate_stage(rows);ref=summarize_refinement(rows,'B')['all_valid_output']
            group_summary[f'{t}px/{name}']=dict(pairs=len(rows),stage=st,refinement=ref,gt3_hull=stats([r['paths']['B']['geometry']['gt3_source_coverage']['hull_area_fraction'] for r in rows]),
                gt3_points=stats([r['paths']['B']['geometry']['gt_residual_inliers3'] for r in rows]),
                ransac_ratio=stats([r['paths']['B']['geometry']['production_ransac_inlier_ratio'] for r in rows]),
                aux_success_counts={p:sum(r['all_paths'][p]['evaluation']['success'][str(t)] for r in rows) for p in PATHS})
            paired_groups.append(dict(threshold_px=t,group=name,pairs=len(rows),H1_per_G_micro=st['end_to_end'][0],H3_per_H2_micro=st['conditional'][1],H1_per_G_macro=st['per_pair_coverage_distributions']['H1']['mean'],H3_per_H2_macro=st['per_pair_conditional_distributions']['H3/H2']['mean'],B_gt3_points_mean=group_summary[f'{t}px/{name}']['gt3_points']['mean'],B_gt3_hull_mean=group_summary[f'{t}px/{name}']['gt3_hull']['mean'],B_refine_mean_delta_px=ref['mean_delta_px']))
    write(out/'success_cross_tables.json',cross);write(out/'paired_group_details.json',group_summary);csvwrite(out/'paired_groups.csv',paired_groups)
    usable_summary={}
    for t in [3,5]:
        rows=[x for r in records for x in r['A1_usable'][str(t)]]
        retained=[x for x in rows if x['B_after_px'] is not None]
        usable_summary[str(t)]=dict(total=len(rows),reason_counts=dict(Counter(x['reason'] for x in rows)),per_pair_usable=stats([len(r['A1_usable'][str(t)]) for r in records]),
            retained=len(retained),retained_residual_exact=sum(x['residuals_exact_if_retained'] for x in retained),
            retained_after_delta_px=stats([x['B_after_px']-x['A1_after_px'] for x in retained]))
    write(out/'A1_usable_tracking.json',usable_summary)
    refinement={name:summarize_refinement(records,name) for name in PATHS};write(out/'refinement_summary.json',refinement)
    metric_rows=[];final_metrics={};ci={}
    for name in PATHS:
        es=[r['all_paths'][name]['evaluation'] for r in records];metric=summarize_evaluations(es)
        metric['solved_p90_rmse_px']=stats([e['rmse_px'] for e in es])['p90'];metric['mean_output_points']=stats([r['all_paths'][name]['geometry']['input_points'] for r in records])['mean']
        metric['mean_gt3_points']=stats([r['all_paths'][name]['geometry']['gt_residual_inliers3'] for r in records])['mean']
        metric['mean_gt3_hull']=stats([r['all_paths'][name]['geometry']['gt3_source_coverage']['hull_area_fraction'] for r in records])['mean']
        metric['nominal_retained_total']=sum(r['all_paths'][name]['stage_counts']['H4'] if name in ['A1','B'] else r['all_paths'][name]['nominal']['H4'] for r in records)
        metric['mean_gt3_purity']=stats([r['all_paths'][name]['geometry']['gt_residual_inlier_ratio3'] for r in records])['mean']
        metric['paired_sr_changes']={str(t):dict(improved=sum(not r['paths']['B']['evaluation']['success'][str(t)] and r['all_paths'][name]['evaluation']['success'][str(t)] for r in records),worsened=sum(r['paths']['B']['evaluation']['success'][str(t)] and not r['all_paths'][name]['evaluation']['success'][str(t)] for r in records)) for t in [3,5]}
        final_metrics[name]=metric
        if len(records)==952:ci[name]={str(t):bootstrap_delta(records,name,t,resamples) for t in [3,5]}
        metric_rows.append(dict(path=name,gt_assisted=name.startswith('B_diag'),total=len(records),solved=metric['solved_pairs'],failed=metric['failed_pairs'],SR3_pct=metric['success_rate@3px']*100,SR5_pct=metric['success_rate@5px']*100,median_rmse_px=metric['solved_median_rmse_px'],p90_rmse_px=metric['solved_p90_rmse_px'],mean_output_points=metric['mean_output_points'],nominal_retained_total=metric['nominal_retained_total'],mean_gt3_points=metric['mean_gt3_points'],mean_gt3_purity=metric['mean_gt3_purity'],mean_gt3_hull=metric['mean_gt3_hull']))
    write(out/'final_metrics.json',final_metrics);csvwrite(out/'final_metrics.csv',metric_rows);write(out/'paired_bootstrap.json',ci)
    stratified=[]
    for (factor,bin_),rows in sorted(mechanism_pair_bins.items()):
        counts={k:sum(r[k] for r in rows) for k in ['G','H1','H2','H3','H4']}
        stratified.append(dict(factor=factor,bin=bin_,pairs=len(rows),**counts,H1_G_micro=ratio(counts['H1'],counts['G']),H3_H2_micro=ratio(counts['H3'],counts['H2']),H4_G_micro=ratio(counts['H4'],counts['G']),H1_G_macro=stats([ratio(r['H1'],r['G']) for r in rows])['mean'],H3_H2_macro=stats([ratio(r['H3'],r['H2']) for r in rows])['mean']))
    csvwrite(out/'mechanism_strata.csv',stratified)
    mechanism=Counter();raw_ranks=[];prob_ranks=[];fanout=Counter()
    for r in records:
        for m in r['mechanism_members']:mechanism[m['rejection']]+=1;raw_ranks.append(m['representative_raw_rank']);prob_ranks.append(m['representative_probability_rank_with_no_match'])
        fanout.update({k:int(v) for k,v in r['mechanism_summary']['source_domain_target_count_hist'].items()})
    write(out/'mechanism_summary.json',dict(rejection_G_member_counts=dict(mechanism),representative_raw_rank=stats(raw_ranks),representative_probability_rank_with_no_match=stats(prob_ranks),
         raw_rank1=sum(x==1 for x in raw_ranks),raw_rank_le4=sum(x<=4 for x in raw_ranks),source_domain_target_count_hist=dict(fanout),
         source_domains_with_G=sum(r['mechanism_summary']['source_domains_with_G'] for r in records),source_domains_multi_target=sum(r['mechanism_summary']['source_domains_with_multiple_target_domains'] for r in records)))
    # Retain compact per-pair series for independent macro/grouped analyses.
    csvwrite(out/'per_pair_stage_counts.csv',[dict(index=r['index'],pair_id=r['pair_id'],parent_image_id=r['parent_image_id'],**{k:r['paths']['B']['stage_counts'][k] for k in ['G','H1','H2','H3','H4','H5']},loss_S1=r['paths']['B']['stage_counts']['unique_losses'][0],loss_EC=r['paths']['B']['stage_counts']['unique_losses'][1],loss_mutual=r['paths']['B']['stage_counts']['unique_losses'][2],loss_S4=r['paths']['B']['stage_counts']['unique_losses'][3]) for r in records])
    exclusion=Counter();removal=Counter()
    for r in records:exclusion.update(r['G_exclusions']);removal.update(r['paths']['B']['stage_counts']['removed_record_counts'])
    write(out/'exclusions_and_removals.json',dict(G=exclusion,S3_S4_record_removals=removal))
    # Case selection is a declared deterministic presentation rule, not tuning.
    case_specs=[('A1_success_B_failure_candidate_helped',lambda r:group_name(r,5)=='A1_success__B_failure' and r['gt_assisted']['B_diag_candidate_selection']['evaluation']['success']['5']),
                ('A1_success_B_failure_member_helped',lambda r:group_name(r,5)=='A1_success__B_failure' and r['gt_assisted']['B_diag_member_selection']['evaluation']['success']['5']),
                ('A1_success_B_failure_neither_single_helped',lambda r:group_name(r,5)=='A1_success__B_failure' and not r['gt_assisted']['B_diag_candidate_selection']['evaluation']['success']['5'] and not r['gt_assisted']['B_diag_member_selection']['evaluation']['success']['5']),
                ('B_success',lambda r:r['paths']['B']['evaluation']['success']['5'])]
    cases=[];seen=set()
    for label,predicate in case_specs:
        candidates=sorted([r for r in records if predicate(r) and r['index'] not in seen],key=lambda r:r['index'])
        if candidates:r=candidates[0];seen.add(r['index']);cases.append(dict(label=label,index=r['index'],pair_id=r['pair_id'],filename=f"case_{r['index']:04d}.png"))
    write(out/'cases.json',cases)
    quality=table(['路径','SR3 / SR5','求解/总数','RMSE中位/P90','平均输出/GT3点','名义保留总量','GT3平均纯度/凸包'],[[r['path'],f"{r['SR3_pct']:.2f}% / {r['SR5_pct']:.2f}%",f"{r['solved']}/{r['total']}",f"{f(r['median_rmse_px'])}/{f(r['p90_rmse_px'])}",f"{f(r['mean_output_points'])}/{f(r['mean_gt3_points'])}",r['nominal_retained_total'],f"{f(r['mean_gt3_purity'])}/{f(r['mean_gt3_hull'])}"] for r in metric_rows])
    stage_table=table(['阶段','唯一成员对','占G','条件保留','相对上一阶段流失'],[[k,stage[k],f(ratio(stage[k],stage['G'])), '—' if k=='H1' else f(stage['conditional'][i-1]),stage['unique_losses'][i]] for i,k in enumerate(['H1','H2','H3','H4'])])
    (out/'tables.md').write_text(quality+'\n\n'+stage_table+'\n\n'+table(['阈值','分组','对数','H1/G（macro）','H3/H2（macro）','B GT3点/凸包'],[[r['threshold_px'],r['group'],r['pairs'],f(r['H1_per_G_macro']),f(r['H3_per_H2_macro']),f"{f(r['B_gt3_points_mean'])}/{f(r['B_gt3_hull_mean'])}"] for r in paired_groups])+'\n')
    print(quality);print(stage_table);print('cross',cross)
    print('parent groups',len({r['parent_image_id'] for r in records}))

if __name__=='__main__':main()

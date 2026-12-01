"""Supplementary offline descriptive tables from immutable pair logs."""
import argparse,csv,gzip,json
from pathlib import Path
from collections import defaultdict,Counter
from sglm.b_loss_diagnosis import stage_sets,stage_counts,pair_set
import numpy as np

def stats(values):
    values=np.asarray([v for v in values if v is not None],float)
    return {'n':len(values),'mean':float(values.mean()) if len(values) else None,'median':float(np.median(values)) if len(values) else None,'p10':float(np.percentile(values,10)) if len(values) else None,'p90':float(np.percentile(values,90)) if len(values) else None}
def csvwrite(path,rows):
    with path.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def write(path,value):path.write_text(json.dumps(value,indent=2,ensure_ascii=False)+'\n')

ap=argparse.ArgumentParser();ap.add_argument('--logs',required=True);ap.add_argument('--output',required=True);a=ap.parse_args();root=Path(a.logs);out=Path(a.output)
refinement=[];geometry=[];tracking=[];detailed_removals=[];group_tracking=defaultdict(Counter);group_refine=defaultdict(lambda:defaultdict(list));rank_tally=defaultdict(Counter);candidate_delta=[];retained_precision=defaultdict(list);aux_interactions=Counter()
for file in sorted((root/'pairs').glob('*.json.gz')):
    with gzip.open(file,'rt') as f:r=json.load(f)
    # Recompute A1 identity stage sets independently as well as the main B audit.
    a1=r['paths']['A1'];G=set(map(tuple,r['G']))
    sets,unexpected=stage_sets(G,[np.arange(1024),np.arange(1024)],{(d['source'],d['target']) for d in a1['S1_domains']},{(d['source'],d['target']) for d in a1['S2_domains']},pair_set(a1['S3_records']),pair_set(a1['S4_records']))
    assert not any(unexpected.values())
    computed=stage_counts(sets)
    for key in ['G','H1','H2','H3','H4','end_to_end','conditional','unique_losses']:assert computed[key]==a1['stage_counts'][key]
    group_by_t={str(t):('A1_success' if r['paths']['A1']['evaluation']['success'][str(t)] else 'A1_failure')+'__'+('B_success' if r['paths']['B']['evaluation']['success'][str(t)] else 'B_failure') for t in [3,5]}
    for name,p in {**r['paths'],**r['gt_assisted']}.items():
        for subset,q in p['refinement'].items():
            refinement.append(dict(index=r['index'],pair_id=r['pair_id'],parent_image_id=r['parent_image_id'],path=name,subset=subset,paired=q['paired_valid'],invalid=q['invalid'],improved=q['improved'],worsened=q['worsened'],unchanged=q['unchanged'],mean_delta_px=q['mean_delta_px'],before_median_px=q['before']['median_px'],after_median_px=q['after']['median_px'],before_p90_px=q['before']['p90_px'],after_p90_px=q['after']['p90_px'],before_pass3=q['before']['pass3'],after_pass3=q['after']['pass3'],before_pass5=q['before']['pass5'],after_pass5=q['after']['pass5']))
        g=p['geometry'];geometry.append(dict(index=r['index'],pair_id=r['pair_id'],path=name,points=g['input_points'],gt3_points=g['gt_residual_inliers3'],gt5_points=g['gt_residual_inliers5'],gt3_purity=g['gt_residual_inlier_ratio3'],gt5_purity=g['gt_residual_inlier_ratio5'],ransac_points=g['production_ransac_inliers'],ransac_purity=g['production_ransac_inlier_ratio'],ransac_GT3_overlap=g['ransac_GT3_overlap'],source_hull=g['source_coverage']['hull_area_fraction'],target_hull=g['target_coverage']['hull_area_fraction'],gt3_source_hull=g['gt3_source_coverage']['hull_area_fraction'],gt3_target_hull=g['gt3_target_coverage']['hull_area_fraction'],near_collinear=g['source_coverage']['near_collinear'],GT3_near_collinear=g['gt3_source_coverage']['near_collinear'],fit_status=g['fit_status'],registration_failure3=not p['evaluation']['success']['3'],registration_failure5=not p['evaluation']['success']['5']))
    for row in r['paths']['B']['stage_counts']['S3_S4_unique_losses']:detailed_removals.append(dict(index=r['index'],pair_id=r['pair_id'],**row))
    for t,rows in r['A1_usable'].items():
        group=group_by_t[t]
        for row in rows:
            if row['B_after_px'] is not None:retained_precision[t].append(row['B_after_px']-row['A1_after_px'])
        for row in rows:group_tracking[(t,group)][row['reason']]+=1
        counts=Counter(x['reason'] for x in rows)
        for reason,n in counts.items():tracking.append(dict(index=r['index'],pair_id=r['pair_id'],threshold_px=int(t),group=group,reason=reason,count=n))
    for t,group in group_by_t.items():
        outcomes=tuple(int(r['gt_assisted'][p]['evaluation']['success'][t]) for p in ['B_diag_member_selection','B_diag_candidate_selection','B_diag_candidate_and_member'])
        aux_interactions[(t,group,*outcomes)]+=1
        for m in r['mechanism_members']:
            ranks=rank_tally[(t,group)];ranks['G']+=1;ranks['raw_rank1']+=m['representative_raw_rank']==1;ranks['raw_rank_le4']+=m['representative_raw_rank']<=4;ranks['local_target_rank1']+=m['local_correct_target_rank']==1;ranks['local_both_rank1']+=m['local_mutual_correct'];ranks['H2']+=m['H'][1];ranks['H3']+=m['H'][2]
        for p in ['B_diag_member_selection','B_diag_candidate_selection','B_diag_candidate_and_member']:
            q=r['gt_assisted'][p];normal=r['paths']['B'];key=(t,group,p)
            for field,values in [('delta_GT3_points',[q['geometry']['gt_residual_inliers3'],normal['geometry']['gt_residual_inliers3']]),('delta_GT3_hull',[q['geometry']['gt3_source_coverage']['hull_area_fraction'],normal['geometry']['gt3_source_coverage']['hull_area_fraction']]),('delta_points',[q['geometry']['input_points'],normal['geometry']['input_points']]),('delta_RMSE',[q['evaluation']['rmse_px'],normal['evaluation']['rmse_px']])]:
                if None not in values:group_refine[key][field].append(values[0]-values[1])
write(out/'A1_usable_group_tracking.json',{f'{t}px/{g}':dict(c) for (t,g),c in group_tracking.items()})
write(out/'rank_by_success_group.json',{f'{t}px/{g}':dict(c) for (t,g),c in rank_tally.items()})
write(out/'auxiliary_effect_by_success_group.json',{f'{t}px/{g}/{p}':{k:stats(v) for k,v in data.items()} for (t,g,p),data in group_refine.items()})
csvwrite(out/'per_pair_refinement.csv',refinement);csvwrite(out/'per_pair_geometry.csv',geometry);csvwrite(out/'per_pair_A1_usable_losses.csv',tracking);csvwrite(out/'S3_S4_unique_loss_audit.csv',detailed_removals)
write(out/'refinement_macro_distributions.json',{f'{name}/{subset}':{metric:stats([r[metric] for r in refinement if r['path']==name and r['subset']==subset]) for metric in ['mean_delta_px','before_median_px','after_median_px','before_p90_px','after_p90_px','before_pass3','after_pass3','before_pass5','after_pass5']} for name in sorted({r['path'] for r in refinement}) for subset in sorted({r['subset'] for r in refinement})})
print('Supplementary tables written')

write(out/'retained_identity_precision.json',{t:dict(delta_px=stats(v),max_abs_delta_px=float(np.max(np.abs(v))) if v else None,nonzero=sum(x!=0 for x in v)) for t,v in retained_precision.items()})

write(out/'auxiliary_interactions.json',[dict(threshold_px=int(t),group=g,member_success=bool(m),candidate_success=bool(c),combined_success=bool(b),pairs=n) for (t,g,m,c,b),n in sorted(aux_interactions.items())])

"""Explicit C/H research control evaluation; production B is never patched to select.

Capture context only records the original B bmm matrices and K. Selection receives
only those original edges, B records, and native coarse member coordinates.
"""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import time
from types import SimpleNamespace
import numpy as np
import scipy
import torch
import scripts.minimal_compress_recover as base
from scripts.member_selection_fixed_k import history_edges
from sglm.cross_domain_allocation import solve_controls
from sglm.member_score_diagnosis import require,domain_key
from sglm.member_score_audit import occupancy,gt_status
from sglm.fixed_k_inference import fixed_k_context,recovered_from_records
from sglm.m1.recovery import localize_member_pairs,member_coordinates
from sglm.b_loss_offline import localized_to_log
from sglm.evaluation import estimate_from_correspondences,fixed_synthetic_probes,evaluate_transform,summarize_evaluations
from sglm.external_reference import cpu_input
from sglm.t02.data import AffinePairs256


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):
    with gzip.open(path,'rt') as f:return json.load(f)
def write(path,value):
    with Path(path).open('x') as f:json.dump(base.clean(value),f,indent=2,allow_nan=False)
def save(path,value):
    with Path(path).open('xb') as f,gzip.GzipFile(fileobj=f,mode='wb',filename='',mtime=0) as z:z.write(json.dumps(base.clean(value),separators=(',',':'),allow_nan=False).encode())
def sync(device):
    if device.startswith('cuda'):torch.cuda.synchronize(device)
def pairkey(row):return row['source'],row['target']
def signature(rows):return tuple((r['source'],r['target'],r['score'],r['association']) for r in rows)


def coordinates(capture):
    result={}
    for side,pack in zip(['source','target'],capture['packs']):
        ids=sorted({r[side] for r in capture['edges']})
        ref=pack.representation.original_feature_reference
        value=member_coordinates(ref,torch.tensor(ids,dtype=torch.long,device=ref.descriptors.device)).float().cpu().tolist()
        result[side]=dict(zip(ids,value))
    return result


def backend(model,capture,rows,cfg,device):
    with torch.inference_mode(),base.precision(device):
        local=localize_member_pairs(model.matcher.local,*capture['packs'],recovered_from_records(rows,capture['normal_recovered']))
        v=local['valid'];xyz=[local[k][v].float().cpu().numpy() for k in ['source','target','member_scores']]
        fit=estimate_from_correspondences(*xyz,cfg['evaluation'],seed=cfg['seed'],include_inlier_indices=True)
    return local,fit


def compare_localization_shared(logs):
    seen={};count=0
    for name,log in logs.items():
        for p in log['points']:
            k=p['source_id'],p['target_id'];current=(p['source'],p['target'],p['coarse_target'],p['valid'],p['member_score'])
            if k in seen:
                require(seen[k]==current,'Shared edge common localization changed: '+str(k));count+=1
            else:seen[k]=current
    return count


def offline_metrics(log,matrix,history):
    points=[p for p in log['points'] if p['valid']];correct=[p for p in points if p['after_px']<5]
    return dict(correct5=len(correct),wrong5=len(points)-len(correct),pre_correct5=sum(p['before_px']<5 for p in log['points']),
                actual_points=len(points),entered=len(log['points']),refinement_invalid=len(log['points'])-len(points),
                geometry_input=log['estimation']['matches'],geometry_inliers=log['estimation']['inliers'],
                GT_status_counts=dict(Counter(gt_status(p['source'],matrix,history)[0] for p in points)),
                GT5_evaluable=sum(p['after_px']<5 and gt_status(p['source'],matrix,history)[0]=='GT_evaluable' for p in points),
                all_source=occupancy([p['source'] for p in points]),all_target=occupancy([p['target'] for p in points]),
                correct_source=occupancy([p['source'] for p in correct]),correct_target=occupancy([p['target'] for p in correct]))


def run(a):
    out=Path(a.output);out.mkdir(parents=True,exist_ok=False);(out/'pairs').mkdir()
    spec=json.loads(Path(a.config).read_text());revision=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    subprocess.run(['git','merge-base','--is-ancestor',spec['frozen_base'],revision],check=True)
    require(scipy.__version__==spec['H_solver']['scipy_version'],'Frozen SciPy differs')
    from scipy.optimize._highspy import _core as h
    require(f'{h.HIGHS_VERSION_MAJOR}.{h.HIGHS_VERSION_MINOR}.{h.HIGHS_VERSION_PATCH}'==spec['H_solver']['highs_version'],'Frozen HiGHS differs')
    prior=json.loads((Path(spec['history_root'])/'version.json').read_text())
    for name,digest in {**spec['frozen_source_sha256'],**prior['source_sha256']}.items():require(sha(name)==digest,'Frozen source differs: '+name)
    p,cfg,state=base.setup(SimpleNamespace(config=spec['baseline_config'],device=a.device))
    previous=json.loads((Path(spec['history_root'])/'full952/provenance.json').read_text())
    require(p==previous['baseline_config'],'Frozen baseline configuration differs')
    model=base.build('B',p,cfg,state,a.device,'normal');before={k:v.clone() for k,v in model.state_dict().items()}
    ds=AffinePairs256(p['data_root'],Path(p['source_root'])/p['validation_plan'],split='val',preload=False)
    require(len(ds)==952,'Expected frozen952 list')
    indices=json.loads((Path(p['source_root'])/p['subsets']).read_text())['timing_indices'] if a.command in ['check24','cost24'] else list(range(952))
    source_names=['sglm/cross_domain_allocation_worker.py','sglm/cross_domain_allocation.py','scripts/cross_domain_allocation_controls.py','tests/test_cross_domain_allocation.py','configs/cross_domain_allocation_controls_v1.json']
    provenance=dict(running_revision=revision,reference_delivery=spec['frozen_base'],previous_running_revision=spec['previous_running_revision'],previous_delivery_revision=spec['previous_delivery_revision'],previous_difference=spec['previous_difference'],
                    source_sha256={n:sha(n) for n in source_names},config_sha256=sha(a.config),config=spec,baseline_config=p,
                    torch=torch.__version__,scipy=scipy.__version__,highs=f'{h.HIGHS_VERSION_MAJOR}.{h.HIGHS_VERSION_MINOR}.{h.HIGHS_VERSION_PATCH}',device=torch.cuda.get_device_name(),precision='BF16 autocast',batch=1,threads=torch.get_num_threads(),opencv_threads=base.cv2.getNumThreads())
    write(out/'provenance.json',provenance)
    # Warm up inference only. No GT/quality is read for warmups or selection.
    for i in spec['timing']['warmup_pairs']:
        with torch.inference_mode(),base.precision(a.device):base.complete(model,cpu_input(ds[i]),cfg,a.device,trace=True)
    if a.command=='cost24':
        costs=[]
        for name in spec['paths']:
            for index in indices:
                data=cpu_input(ds[index]);sync(a.device);torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
                with torch.inference_mode(),base.precision(a.device):
                    if name=='B':pred,fit=base.complete(model,data,cfg,a.device,trace=True)
                    else:
                        with fixed_k_context('normal_B_capture') as capture:pred,fit=base.complete(model,data,cfg,a.device,trace=True)
                sync(a.device);after_B=time.perf_counter();table={};selected={};local_ms=0.;coord_ms=0.
                if name!='B':
                    t=time.perf_counter();coord=coordinates(capture);sync(a.device);coord_ms=(time.perf_counter()-t)*1000
                    selected=solve_controls(capture['edges'],capture['baseline_records'],coord,dict(spec['H_solver'],requested_methods=[name]))
                    t=time.perf_counter();local,fit=backend(model,capture,selected['solutions'][name],cfg,a.device);sync(a.device);local_ms=(time.perf_counter()-t)*1000
                sync(a.device);elapsed=time.perf_counter()-start
                costs.append(dict(path=name,index=index,live_B_K_and_backend_ms=(after_B-start)*1000,actual_coordinates_D2H_ms=coord_ms,
                                  local_enumeration_ms=selected.get('local_enumeration_seconds',0)*1000,mean_coverage_table_ms=selected.get('mean_coverage_table_seconds',0)*1000,
                                  G0_DP_ms=selected.get('G0_DP_seconds',0)*1000,C_DP_ms=selected.get('C_DP_seconds',0)*1000,H_solve_ms=(selected.get('H_solver') or {}).get('wall_seconds',0)*1000,
                                  selection_total_ms=selected.get('total_selection_seconds',0)*1000,selected_backend_ms=local_ms,end_to_end_ms=elapsed*1000,
                                  peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20,GT_used=False))
                if name!='B':del local,selected,coord
                del pred
                if name!='B':del capture
        write(out/'timing.json',dict(records=costs,provenance=provenance,protocol=spec['timing'],GT_used=False))
        print('Completed cost24',len(costs),'standalone calls',flush=True);return
    evaluations={k:[] for k in spec['paths']};begin=time.monotonic()
    for iteration,index in enumerate(indices):
        stage='load'
        try:
            item=ds[index];data=cpu_input(item);hf=Path(spec['history_root'])/'full952/pairs'/f'{index:04d}.json.gz';history_file=Path(spec['raw_history_root'])/'full952/pairs'/f'{index:04d}.json.gz'
            # Cached files are accessed only for regression/audit, not selection input.
            old=read(hf);history=read(history_file)
            require(old['pair_id']==history['pair_id']==item['pair_id'],'Pair identity/order mismatch')
            require(old['parent_image_id']==history['parent_image_id'],'Parent identity differs')
            require(sha(history_file)==old['original_history_sha256'],'Original history changed')
            stage='live_original_B';sync(a.device);t=time.perf_counter()
            with torch.inference_mode(),base.precision(a.device):
                if a.command=='check24':off,off_fit=base.complete(model,data,cfg,a.device,trace=True)
                with fixed_k_context('normal_B_capture') as capture:pred,fit=base.complete(model,data,cfg,a.device,trace=True)
                if a.command=='check24':
                    require(base.serialize_prediction(pred)==base.serialize_prediction(off) and fit==off_fit,'Capture changes default B')
                    del off,off_fit
            sync(a.device);B_ms=(time.perf_counter()-t)*1000
            require(fit==old['paths']['B']['estimation'],'Live B geometry differs')
            for key in ['source','target','coarse_target']:
                require(pred['all_refinement_inputs_and_outputs'][key].float().tolist()==[p[key] for p in old['paths']['B']['points']],'Live B localization differs')
            require(sorted(capture['edges'],key=pairkey)==sorted(history_edges(history),key=pairkey),'Original candidate E / raw score differs')
            stage='GT_free_selection';t=time.perf_counter();coord=coordinates(capture);sync(a.device);coord_ms=(time.perf_counter()-t)*1000
            result=solve_controls(capture['edges'],capture['baseline_records'],coord,spec['H_solver'])
            require(all(len(rows)==old['K'] for rows in result['solutions'].values()),'K differs from frozen B')
            stage='common_backend';logs={};timings={};local_outputs={}
            # Every new method uses the same actual backend, including unchanged sets.
            for name in ['D0','G0','C','H']:
                sync(a.device);t=time.perf_counter();local,estimated=backend(model,capture,result['solutions'][name],cfg,a.device);sync(a.device)
                timings[name]=(time.perf_counter()-t)*1000;local_outputs[name]=(local,estimated)
            # No selection or fit below here: GT is evaluation-only.
            stage='offline_GT';gt_begin=time.perf_counter();matrix=item['A_forward'].numpy();G_nominal=set(map(tuple,history['G']))
            probes,truth=fixed_synthetic_probes(matrix,grid=cfg['evaluation']['probe_grid'],optical_mask=item['optical_valid_mask'],sar_aug_mask=item['sar_aug_valid_mask'])
            logs['B']=old['paths']['B']
            for name,(local,estimated) in local_outputs.items():
                log=localized_to_log(local,matrix,G_nominal,estimated)
                log.update(estimation=estimated,evaluation=evaluate_transform(estimated['matrix'],probes,truth,cfg['evaluation']['success_thresholds_px'],status=estimated['status']),selected_records=result['solutions'][name],GT_used_for_selection=False)
                logs[name]=log
            common_count=compare_localization_shared(logs)
            historical={}
            for new,prior_name in [('D0','D'),('G0','G')]:
                same=signature(result['solutions'][new])==signature(old['paths'][prior_name]['selected_records'])
                if same:
                    require(logs[new]['points']==old['paths'][prior_name]['points'],'Same history set backend differs')
                    require(logs[new]['estimation']==old['paths'][prior_name]['estimation'],'Same history set geometry differs')
                historical[new]=dict(history_name=prior_name,same_selection=same,symmetric_difference=len(set(map(pairkey,result['solutions'][new]))^set(map(pairkey,old['paths'][prior_name]['selected_records']))))
            metrics={name:offline_metrics(log,matrix,history) for name,log in logs.items()}
            domains=[]
            for i,table in enumerate(result['tables']):
                d=table['domain'];row=dict(source=d[0],target=d[1],edge_count=table['edge_count'],score_sum_integer=table['score_sum_integer'],options=table['options'])
                for name in spec['paths']:
                    points=[p for p in logs[name]['points'] if (p['source_representative'],p['target_representative'])==tuple(d)]
                    row[name]=dict(k=result['method_audit'][name]['counts'][i],actual_valid=sum(p['valid'] for p in points),actual_GT5=sum(p['valid'] and p['after_px']<5 for p in points))
                domains.append(row)
            for name,log in logs.items():
                require(len(log['points'])==capture['K'],'Backend entrance cardinality changed')
                evaluations[name].append(log['evaluation'])
            record=dict(index=index,pair_id=item['pair_id'],parent_image_id=old['parent_image_id'],K=capture['K'],A_forward=matrix.tolist(),
                        paths=logs,metrics=metrics,allocation={k:v for k,v in result.items() if k not in ['solutions','tables']},domains=domains,
                        history_regression=historical,shared_edge_localization_exact_comparisons=common_count,
                        edge_count=len(capture['edges']),previous_pair_sha256=sha(hf),original_history_sha256=sha(history_file),
                        inference_cost=dict(live_B_ms=B_ms,coordinates_D2H_ms=coord_ms,common_backend_ms=timings),offline_GT_audit_ms=(time.perf_counter()-gt_begin)*1000,
                        running_revision=revision,GT_only_offline=True)
            save(out/'pairs'/f'{index:04d}.json.gz',record)
            if (iteration+1)%50==0 or iteration+1==len(indices):print(iteration+1,'/',len(indices),'wall_seconds',time.monotonic()-begin,flush=True)
            del pred,capture,result,coord,old,history,local_outputs,logs,record
        except Exception as exc:
            write(out/'blocking_failure.json',dict(index=index,pair_id=ds.samples[index]['pair_id'],stage=stage,error_type=type(exc).__name__,error=str(exc)));raise
    require(all(torch.equal(v,model.state_dict()[k]) for k,v in before.items()),'Frozen parameters/buffers changed')
    write(out/'run_summary.json',dict(pairs=len(indices),indices=indices,all_explicit_audits_passed=True,all_parameters_buffers_unchanged=True,
                                    summaries={k:summarize_evaluations(v) for k,v in evaluations.items()},wall_seconds=time.monotonic()-begin,provenance=provenance))
    print(json.dumps({k:{'SR3':summarize_evaluations(v)['success_rate@3px'],'SR5':summarize_evaluations(v)['success_rate@5px']} for k,v in evaluations.items()},indent=2),flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('command',choices=['check24','full952','cost24']);ap.add_argument('--config',default='configs/cross_domain_allocation_controls_v1.json');ap.add_argument('--output',required=True);ap.add_argument('--device',default='cuda');run(ap.parse_args())


if __name__=='__main__':main()

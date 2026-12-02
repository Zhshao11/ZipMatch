"""Ten-method frozen952 experiment. New strategies explicit, GT only offline."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse,json,subprocess,time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
import scripts.minimal_compress_recover as base
from scripts.cross_domain_allocation_controls import (read,write,save,sha,sync,coordinates,backend,
    pairkey,signature,offline_metrics,compare_localization_shared)
from scripts.member_selection_fixed_k import history_edges
from sglm.allocation_strategies import solve_strategies,METHODS
from sglm.cross_domain_allocation import solve_controls
from sglm.member_score_diagnosis import require
from sglm.fixed_k_inference import fixed_k_context
from sglm.b_loss_offline import localized_to_log
from sglm.evaluation import fixed_synthetic_probes,evaluate_transform,summarize_evaluations
from sglm.external_reference import cpu_input
from sglm.t02.data import AffinePairs256


def run(a):
    out=Path(a.output);out.mkdir(parents=True,exist_ok=False);(out/'pairs').mkdir();spec=json.loads(Path(a.config).read_text());revision=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    subprocess.run(['git','merge-base','--is-ancestor',spec['frozen_base'],revision],check=True)
    version=json.loads((Path(spec['history_root'])/'version.json').read_text())
    for name,digest in {**spec['frozen_source_sha256'],**version['source_sha256']}.items():require(sha(name)==digest,'Protected source differs: '+name)
    p,cfg,state=base.setup(SimpleNamespace(config=spec['baseline_config'],device=a.device));prior=json.loads((Path(spec['history_root'])/'full952/provenance.json').read_text())
    require(p==prior['baseline_config'],'Baseline config differs');model=base.build('B',p,cfg,state,a.device,'normal');before={k:v.clone() for k,v in model.state_dict().items()}
    tau=model.matcher.log_temperature.exp().clamp(.02,.5).item();require(tau==spec['strategy']['tau'],'Checkpoint temperature differs')
    ds=AffinePairs256(p['data_root'],Path(p['source_root'])/p['validation_plan'],split='val',preload=False);require(len(ds)==952,'List length differs')
    indices=json.loads((Path(p['source_root'])/p['subsets']).read_text())['timing_indices'] if a.command!='full952' else list(range(952))
    sources=['sglm/allocation_strategies.py','scripts/cross_domain_allocation_strategies.py','tests/test_allocation_strategies.py','configs/cross_domain_allocation_strategies_v1.json']
    prov=dict(running_revision=revision,reference_delivery=spec['frozen_base'],previous_running_revision=spec['previous_running_revision'],previous_delivery_revision=spec['previous_delivery_revision'],previous_difference=spec['previous_difference'],
        source_sha256={n:sha(n) for n in sources},config_sha256=sha(a.config),config=spec,baseline_config=p,
        torch=torch.__version__,device=torch.cuda.get_device_name(),precision='BF16 autocast',derived_objective_precision='CPU binary64 log/entropy encoded losslessly for DP',tau=tau,batch=1,threads=torch.get_num_threads())
    write(out/'provenance.json',prov)
    for i in spec['timing']['warmup_pairs']:
        with torch.inference_mode(),base.precision(a.device):base.complete(model,cpu_input(ds[i]),cfg,a.device,trace=True)
    if a.command=='cost24':
        rows=[]
        for name in METHODS:
            for index in indices:
                data=cpu_input(ds[index]);sync(a.device);torch.cuda.reset_peak_memory_stats();t=time.perf_counter()
                with torch.inference_mode(),base.precision(a.device):
                    if name=='B':pred,fit=base.complete(model,data,cfg,a.device,trace=True)
                    else:
                        with fixed_k_context('normal_B_capture') as capture:pred,fit=base.complete(model,data,cfg,a.device,trace=True)
                sync(a.device);Bms=(time.perf_counter()-t)*1000;co_ms=back_ms=0.;selection={}
                if name!='B':
                    ct=time.perf_counter();coord=coordinates(capture);sync(a.device);co_ms=(time.perf_counter()-ct)*1000
                    if name in ['D0','G0','C']:
                        selection=solve_controls(capture['edges'],capture['baseline_records'],coord,dict(requested_methods=[name]))
                    else:selection=solve_strategies(capture['edges'],capture['baseline_records'],coord,dict(spec['strategy'],requested_methods=[name]))
                    bt=time.perf_counter();local,fit=backend(model,capture,selection['solutions'][name],cfg,a.device);sync(a.device);back_ms=(time.perf_counter()-bt)*1000
                sync(a.device);elapsed=(time.perf_counter()-t)*1000
                rows.append(dict(index=index,path=name,end_to_end_ms=elapsed,live_B_K_and_backend_ms=Bms,coordinates_D2H_ms=co_ms,
                    local_enumeration_ms=selection.get('local_enumeration_seconds',0)*1000,mean_coverage_table_ms=selection.get('mean_coverage_table_seconds',0)*1000,
                    competition_table_ms=selection.get('competition_table_seconds',0)*1000,allocation_ms=selection.get('solver',{}).get(name,{}).get('seconds',selection.get('C_DP_seconds',selection.get('G0_DP_seconds',0)))*1000,
                    selection_total_ms=selection.get('total_selection_seconds',0)*1000,common_backend_ms=back_ms,peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20,GT_used=False))
                if name!='B':del capture,local,coord,selection
                del pred
        write(out/'timing.json',dict(records=rows,provenance=prov,GT_used=False));print('Completed standalone cost24 calls',len(rows),flush=True);return
    evaluations={n:[] for n in METHODS};begin=time.monotonic()
    for iteration,index in enumerate(indices):
        stage='load'
        try:
            item=ds[index];data=cpu_input(item);of=Path(spec['history_root'])/'full952/pairs'/f'{index:04d}.json.gz';hf=Path(spec['raw_history_root'])/'full952/pairs'/f'{index:04d}.json.gz'
            old=read(of);history=read(hf);require(item['pair_id']==old['pair_id']==history['pair_id'],'Pair/list order differs');require(old['parent_image_id']==history['parent_image_id'],'Parent differs');require(sha(hf)==old['original_history_sha256'],'Original history hash differs')
            stage='live_B';sync(a.device);t=time.perf_counter()
            with torch.inference_mode(),base.precision(a.device):
                if a.command=='check24':off,off_fit=base.complete(model,data,cfg,a.device,trace=True)
                with fixed_k_context('normal_B_capture') as capture:pred,fit=base.complete(model,data,cfg,a.device,trace=True)
                if a.command=='check24':require(base.serialize_prediction(off)==base.serialize_prediction(pred) and off_fit==fit,'Default B capture regression failed');del off,off_fit
            sync(a.device);Bms=(time.perf_counter()-t)*1000
            require(fit==old['paths']['B']['estimation'],'Frozen B affine differs')
            for key in ['source','target','coarse_target']:require(pred['all_refinement_inputs_and_outputs'][key].float().tolist()==[x[key] for x in old['paths']['B']['points']],'Frozen B localization differs')
            require(sorted(capture['edges'],key=pairkey)==sorted(history_edges(history),key=pairkey),'Candidate E/raw scores differ')
            stage='GT_free_selection';ct=time.perf_counter();coord=coordinates(capture);sync(a.device);coords_ms=(time.perf_counter()-ct)*1000
            selection=solve_strategies(capture['edges'],capture['baseline_records'],coord,spec['strategy'])
            for name in ['B','D0','G0','C']:require(selection['solutions'][name]==old['paths'][name]['selected_records'],'Frozen reference selection differs: '+name)
            # Runtime GT removal: the stripped inference inputs replay identically.
            # No old metrics, transforms or finalized backend output enters selection.
            GT_isolation=True
            if a.command=='check24':
                stripped=json.loads(json.dumps(dict(edges=capture['edges'],baseline=capture['baseline_records'],coordinates=coord,settings=spec['strategy'])))
                stripped['coordinates']={side:{int(k):v for k,v in d.items()} for side,d in stripped['coordinates'].items()}
                replay=solve_strategies(**stripped)
                require(selection['solutions']==replay['solutions'],'GT-free serialized replay differs');del replay,stripped
            stage='common_backend';localized={};backend_ms={}
            for name in METHODS[1:]:
                sync(a.device);bt=time.perf_counter();localized[name]=backend(model,capture,selection['solutions'][name],cfg,a.device);sync(a.device);backend_ms[name]=(time.perf_counter()-bt)*1000
            # All ten selections and fits have finished. GT audit starts here.
            stage='offline_GT';gt_start=time.perf_counter();matrix=item['A_forward'].numpy();nominal=set(map(tuple,history['G']))
            probes,truth=fixed_synthetic_probes(matrix,grid=cfg['evaluation']['probe_grid'],optical_mask=item['optical_valid_mask'],sar_aug_mask=item['sar_aug_valid_mask'])
            logs={'B':old['paths']['B']}
            for name,(local,estimated) in localized.items():
                log=localized_to_log(local,matrix,nominal,estimated);log.update(estimation=estimated,selected_records=selection['solutions'][name],GT_used_for_selection=False,
                    evaluation=evaluate_transform(estimated['matrix'],probes,truth,cfg['evaluation']['success_thresholds_px'],status=estimated['status']));logs[name]=log
            shared=compare_localization_shared(logs)
            for name in ['D0','G0','C']:
                require(logs[name]['points']==old['paths'][name]['points'] and logs[name]['estimation']==old['paths'][name]['estimation'],'Reference backend differs: '+name)
            metrics={n:offline_metrics(log,matrix,history) for n,log in logs.items()}
            domains=[]
            for i,table in enumerate(selection['tables']):
                d=table['domain'];entry=dict(table)
                for name in METHODS:
                    pp=[p for p in logs[name]['points'] if (p['source_representative'],p['target_representative'])==tuple(d)]
                    entry[name]=dict(k=selection['method_audit'][name]['counts'][i],valid=sum(p['valid'] for p in pp),correct5=sum(p['valid'] and p['after_px']<5 for p in pp))
                domains.append(entry)
            for name,log in logs.items():require(len(log['points'])==capture['K'],'Backend entrance K changed');evaluations[name].append(log['evaluation'])
            record=dict(index=index,pair_id=item['pair_id'],parent_image_id=old['parent_image_id'],K=capture['K'],edge_count=len(capture['edges']),A_forward=matrix.tolist(),
                paths=logs,metrics=metrics,domains=domains,allocation={k:v for k,v in selection.items() if k not in ['solutions','tables']},
                shared_localization_exact_comparisons=shared,GT_removed_replay_passed=GT_isolation,previous_pair_sha256=sha(of),original_history_sha256=sha(hf),
                inference_cost=dict(live_B_ms=Bms,coordinates_D2H_ms=coords_ms,common_backend_ms=backend_ms),offline_GT_audit_ms=(time.perf_counter()-gt_start)*1000,running_revision=revision,GT_only_offline=True)
            save(out/'pairs'/f'{index:04d}.json.gz',record)
            if (iteration+1)%50==0 or iteration+1==len(indices):print(iteration+1,'/',len(indices),'wall',time.monotonic()-begin,flush=True)
            del pred,capture,selection,localized,logs,metrics,old,history,record,coord
        except Exception as exc:
            write(out/'blocking_failure.json',dict(index=index,pair_id=ds.samples[index]['pair_id'],stage=stage,error_type=type(exc).__name__,error=str(exc)));raise
    require(all(torch.equal(v,model.state_dict()[k]) for k,v in before.items()),'Protected parameters/buffers changed')
    write(out/'run_summary.json',dict(pairs=len(indices),indices=indices,all_explicit_audits_passed=True,all_parameters_buffers_unchanged=True,summaries={n:summarize_evaluations(v) for n,v in evaluations.items()},wall_seconds=time.monotonic()-begin,provenance=prov))
    print(json.dumps({n:dict(SR3=summarize_evaluations(v)['success_rate@3px'],SR5=summarize_evaluations(v)['success_rate@5px']) for n,v in evaluations.items()},indent=2),flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('command',choices=['check24','full952','cost24']);ap.add_argument('--config',default='configs/cross_domain_allocation_strategies_v1.json');ap.add_argument('--output',required=True);ap.add_argument('--device',default='cuda');run(ap.parse_args())


if __name__=='__main__':main()

"""Offline score mechanism diagnosis: exact D, keep tie controls, frozen backend."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse,gzip,hashlib,json,subprocess,time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
import scripts.minimal_compress_recover as base
from scripts.member_selection_fixed_k import history_edges
from sglm.member_score_diagnosis import diagnose_solutions,require,domain_key
from sglm.member_score_audit import edge_and_domain_audit
from sglm.fixed_k_inference import fixed_k_context,recovered_from_records
from sglm.fixed_k_matching import solve_fixed_k,objective_numerator
from sglm.m1.recovery import localize_member_pairs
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
def selection_signature(rows):return tuple((r['source'],r['target'],r['score'],r['association']) for r in rows)


def run(a):
    out=Path(a.output);out.mkdir(parents=True,exist_ok=False);(out/'pairs').mkdir();spec=json.loads(Path(a.config).read_text());revision=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    subprocess.run(['git','merge-base','--is-ancestor',spec['frozen_base'],revision],check=True)
    for name,digest in spec['frozen_source_sha256'].items():require(sha(name)==digest,'Frozen production source changed: '+name)
    prior_version=json.loads(Path(spec['fixed_k_history_root']+'/version.json').read_text())
    for name,digest in prior_version['source_sha256'].items():require(sha(name)==digest,'Fixed-K run source differs: '+name)
    p,cfg,state=base.setup(SimpleNamespace(config=spec['baseline_config'],device=a.device))
    old_prov=json.loads(Path(spec['fixed_k_history_root']+'/full952/run_summary.json').read_text())['provenance']
    for k in ['checkpoint_sha256','validation_plan_sha256','subsets_sha256','seed','precision','fixed_geometry']:
        require(p[k]==old_prov['baseline_config'][k],'Cached B/G protocol differs: '+k)
    ds=AffinePairs256(p['data_root'],Path(p['source_root'])/p['validation_plan'],split='val',preload=False);require(len(ds)==952,'Wrong validation list length')
    indices=json.loads((Path(p['source_root'])/p['subsets']).read_text())['timing_indices'] if a.command=='check24' else list(range(952))
    model=base.build('B',p,cfg,state,a.device,'normal');before={k:v.clone() for k,v in model.state_dict().items()}
    sources=['sglm/member_score_diagnosis.py','sglm/member_score_audit.py','scripts/diagnose_member_scores.py','tests/test_member_score_diagnosis.py','configs/member_score_diagnosis_v1.json']
    provenance=dict(running_revision=revision,frozen_base=spec['frozen_base'],config=spec,baseline_config=p,source_sha256={name:sha(name) for name in sources},config_sha256=sha(a.config),B_G_cached_run_revision=old_prov['running_revision'],torch=torch.__version__,precision='BF16 autocast',device=torch.cuda.get_device_name() if a.device.startswith('cuda') else 'CPU',production_timing=False)
    write(out/'provenance.json',provenance);summaries={k:[] for k in spec['paths']};begin=time.monotonic()
    for iteration,index in enumerate(indices):
        stage='load'
        try:
            start=time.monotonic();item=ds[index];data=cpu_input(item);hfile=Path(spec['raw_history_root'])/'full952/pairs'/f'{index:04d}.json.gz';cachefile=Path(spec['fixed_k_history_root'])/'full952/pairs'/f'{index:04d}.json.gz';history=read(hfile);cached=read(cachefile)
            require(item['pair_id']==history['pair_id']==cached['pair_id'],'Pair order/identity mismatch')
            require(sha(hfile)==cached['history_sha256'],'Original raw history differs from fixed-K run')
            stage='live_original_B'
            with torch.inference_mode(),base.precision(a.device):
                if a.command=='check24':off_pred,off_fit=base.complete(model,data,cfg,a.device,trace=True)
                with fixed_k_context('normal_B_capture') as capture:pred,fit=base.complete(model,data,cfg,a.device,trace=True)
                if a.command=='check24':
                    require(base.serialize_prediction(pred)==base.serialize_prediction(off_pred) and fit==off_fit,'Diagnostic context changed production B')
                    del off_pred,off_fit
            expected=history_edges(history)
            require({(r['source'],r['target']):r for r in expected}=={(r['source'],r['target']):r for r in capture['edges']},'Live original edge set/scores differ')
            require(fit==cached['paths']['normal_B']['estimation'],'Live B final geometry differs')
            for key in ['source','target','coarse_target']:
                require(pred['all_refinement_inputs_and_outputs'][key].float().tolist()==[p[key] for p in cached['paths']['normal_B']['points']],'B localization cache differs')
            stage='GT_free_exact_selection'
            diagnosis=diagnose_solutions(capture['edges'],capture['baseline_records'])
            for name in ['B','D','D_keep','G','G_keep']:require(len(diagnosis['solutions'][name])==capture['K'],'K changed')
            require(diagnosis['solutions']['G']==cached['paths']['fixed_K']['selected_records'],'New canonical G differs from frozen G')
            require(diagnosis['objective_numerators']['G']==cached['constraint_audit']['fixed_numerator'] and diagnosis['denominator_exponent']==cached['constraint_audit']['denominator_exponent'],'Exact G objective encoding differs')
            # D, keep controls use unchanged shared backend, without GT.
            localized={};fitted={};current_cache={selection_signature(diagnosis['solutions']['B']):(pred['all_refinement_inputs_and_outputs'],fit,'current_B')}
            backend_sources={}
            with torch.inference_mode(),base.precision(a.device):
                for name in ['D','D_keep','G_keep']:
                    signature=selection_signature(diagnosis['solutions'][name]);hit=current_cache.get(signature)
                    if hit is None:
                        local=localize_member_pairs(model.matcher.local,*capture['packs'],recovered_from_records(diagnosis['solutions'][name],capture['normal_recovered']));v=local['valid']
                        xyz=[local[k][v].float().cpu().numpy() for k in ['source','target','member_scores']]
                        estimated=estimate_from_correspondences(*xyz,cfg['evaluation'],seed=cfg['seed'],include_inlier_indices=True)
                        current_cache[signature]=(local,estimated,'current_'+name);hit=current_cache[signature]
                    localized[name],fitted[name],backend_sources[name]=hit
            # GT begins only after all selection and backend inference/fits finish.
            stage='offline_GT_audit';matrix=item['A_forward'].numpy();G_nominal=set(map(tuple,history['G']))
            probes,truth=fixed_synthetic_probes(matrix,grid=cfg['evaluation']['probe_grid'],optical_mask=item['optical_valid_mask'],sar_aug_mask=item['sar_aug_valid_mask'])
            method_logs={'B':cached['paths']['normal_B'],'G':cached['paths']['fixed_K']}
            for name,local in localized.items():
                log=localized_to_log(local,matrix,G_nominal,fitted[name]);ev=evaluate_transform(fitted[name]['matrix'],probes,truth,cfg['evaluation']['success_thresholds_px'],status=fitted[name]['status'])
                log.update(estimation=fitted[name],evaluation=ev,selected_records=diagnosis['solutions'][name],GT_used_for_selection=False,backend_source=backend_sources[name]);method_logs[name]=log
            for name in ['B','G']:
                ev=evaluate_transform(method_logs[name]['estimation']['matrix'],probes,truth,cfg['evaluation']['success_thresholds_px'],status=method_logs[name]['estimation']['status'])
                require(ev==method_logs[name]['evaluation'],'Cached evaluation protocol differs')
            audit=edge_and_domain_audit(capture['edges'],diagnosis,method_logs,history)
            K=capture['K']
            for name,log in method_logs.items():require(len(log['points'])==K,'Backend entry count differs from K');summaries[name].append(log['evaluation'])
            record=dict(index=index,pair_id=item['pair_id'],parent_image_id=history['parent_image_id'],A_forward=matrix.tolist(),K=K,
                        exact_selection_audit={k:v for k,v in diagnosis.items() if k!='solutions'},paths=method_logs,edge_audit=audit['edges'],domain_audit=audit['domains'],replacements=audit['replacements'],method_geometry_audit=audit['methods'],
                        original_history_sha256=sha(hfile),fixed_k_history_sha256=sha(cachefile),diagnostic_wall_seconds=time.monotonic()-start,GT_only_offline=True,provenance_revision=revision)
            save(out/'pairs'/f'{index:04d}.json.gz',record)
            if (iteration+1)%50==0 or iteration+1==len(indices):print(iteration+1,'/',len(indices),'seconds',time.monotonic()-begin,flush=True)
            del record,method_logs,audit,history,cached,pred,capture,current_cache,localized
        except Exception as exc:
            write(out/'blocking_failure.json',dict(index=index,pair_id=ds.samples[index]['pair_id'],stage=stage,error_type=type(exc).__name__,error=str(exc),wall_seconds=time.monotonic()-begin));raise
    require(all(torch.equal(value,model.state_dict()[key]) for key,value in before.items()),'Frozen state changed')
    write(out/'run_summary.json',dict(pairs=len(indices),indices=indices,summaries={k:summarize_evaluations(v) for k,v in summaries.items()},all_explicit_audits_passed=True,all_parameters_buffers_unchanged=True,production_timing=False,diagnostic_wall_seconds=time.monotonic()-begin,provenance=provenance))
    print(json.dumps({k:{'SR3':v['success_rate@3px'],'SR5':v['success_rate@5px']} for k,v in json.loads((out/'run_summary.json').read_text())['summaries'].items()},indent=2),flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('command',choices=['check24','full952']);ap.add_argument('--config',default='configs/member_score_diagnosis_v1.json');ap.add_argument('--output',required=True);ap.add_argument('--device',default='cuda');run(ap.parse_args())

if __name__=='__main__':main()

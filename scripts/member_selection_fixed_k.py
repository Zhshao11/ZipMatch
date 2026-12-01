"""Strict fixed-S2/fixed-K evaluation and deployment-equivalent cost protocol."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse,gzip,hashlib,json,subprocess,time,tracemalloc,resource
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from collections import Counter
import numpy as np
import torch
import scripts.minimal_compress_recover as base
from sglm.fixed_k_matching import solve_fixed_k,objective_numerator,InfeasibleMatching,UnsupportedComponent
from sglm.fixed_k_inference import fixed_k_context,audit_baseline
from sglm.b_loss_diagnosis import pair_set
from sglm.b_loss_offline import nominal_grid,localized_to_log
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
def rss_mib():
    for line in Path('/proc/self/status').read_text().splitlines():
        if line.startswith('VmRSS:'):return int(line.split()[1])/1024


def setup(a):
    spec=json.loads(Path(a.config).read_text());revision=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    subprocess.run(['git','merge-base','--is-ancestor',spec['frozen_base'],revision],check=True)
    for name,digest in spec['frozen_source_sha256'].items():assert sha(name)==digest,name
    p,cfg,state=base.setup(SimpleNamespace(config=spec['baseline_config'],device=a.device))
    return spec,p,cfg,state,revision


def provenance(a,spec,p,revision):
    sources=['sglm/fixed_k_matching.py','sglm/fixed_k_inference.py','scripts/member_selection_fixed_k.py','tests/test_fixed_k_matching.py','configs/member_selection_fixed_k_v1.json']
    return dict(running_revision=revision,frozen_base=spec['frozen_base'],config=spec,baseline_config=p,config_sha256=sha(a.config),source_sha256={n:sha(n) for n in sources},arguments=vars(a),torch=torch.__version__,numpy=np.__version__,precision='BF16 autocast' if a.device.startswith('cuda') else 'FP32',device=torch.cuda.get_device_name() if a.device.startswith('cuda') else 'CPU')


def history_edges(history):
    normal=history['paths']['B'];prob={d['association']:d['probability'] for d in normal['S2_domains']}
    domains=normal['S2_domains'];masks=history['support_maps']
    assert len(prob)==len(domains), 'Duplicate S2 association ID'
    edges=[]
    for original in normal['member_comparison_edges']:
        r={k:original[k] for k in ['source','target','score','domain','representative_source','representative_target','association']}
        # Recorded 50 disallowed edges are negative-score, not mask/norm-invalid.
        if not original['allowed'] and not original['score']<0:raise ValueError('Historical norm/mask status requires explicit audit')
        d=domains[r['domain']]
        if not (0<=r['source']<1024 and 0<=r['target']<1024):raise ValueError('Illegal original member ID')
        if not masks[0]['original_valid'][r['source']] or not masks[1]['original_valid'][r['target']]:raise ValueError('Edge in invalid original mask')
        if r['source'] not in d['source_members'] or r['target'] not in d['target_members']:raise ValueError('Edge crosses S2 support domain')
        assert (r['representative_source'],r['representative_target'],r['association'])==(d['source'],d['target'],d['association'])
        r['representative_probability']=prob[r['association']];edges.append(r)
    return edges


def audit_solution(edges,baseline,result):
    pairs=pair_set(edges);old=pair_set(baseline);new=pair_set(result.selected_records);K=len(baseline)
    assert len(pairs)==len(edges) and old<=pairs and new<=pairs
    assert len({r['source'] for r in baseline})==len({r['target'] for r in baseline})==K
    assert result.cardinality==K and len(new)==K
    mapping={(r['source'],r['target']):r for r in edges}
    assert all(mapping[(r['source'],r['target'])]['score']==r['score'] for r in baseline)
    lower=objective_numerator(baseline,result.denominator_exponent);assert result.objective_numerator>=lower
    old_components=[]
    for c in result.component_audit:
        src=set(c['source_ids']);tgt=set(c['target_ids']);old_components.append(sum(r['source'] in src and r['target'] in tgt for r in baseline))
    domains=sorted({(r['representative_source'],r['representative_target']) for r in edges})
    domain_changes=[dict(source=a,target=b,normal=sum(r['representative_source']==a and r['representative_target']==b for r in baseline),fixed=sum(r['representative_source']==a and r['representative_target']==b for r in result.selected_records)) for a,b in domains]
    return dict(K=K,edge_count=len(edges),negative_edges=sum(r['score']<0 for r in edges),feasible=True,solver_status=result.status,matching_capacity=result.capacity,
                baseline_objective=sum(r['score'] for r in baseline),fixed_objective=result.objective,
                objective_delta=float((result.objective_numerator-lower)/(1<<result.denominator_exponent)),
                baseline_numerator=lower,fixed_numerator=result.objective_numerator,denominator_exponent=result.denominator_exponent,
                exact_lower_bound_satisfied=True,shared_edges=len(old&new),replaced_edges=len(old-new),jaccard=len(old&new)/len(old|new) if old|new else None,
                solve_ms=result.solve_seconds*1000,component_count=len(result.component_audit),component_audit=[dict(c,normal_cardinality=k) for c,k in zip(result.component_audit,old_components)],
                domains=domain_changes,changed_domain_count=sum(d['normal']!=d['fixed'] for d in domain_changes))


def audit_cached(a,spec,p,revision):
    out=Path(a.output);rows=[];begin=time.monotonic()
    for index in range(952):
        h=read(Path(spec['history_root'])/'full952/pairs'/f'{index:04d}.json.gz');edges=history_edges(h);baseline=h['paths']['B']['S4_records']
        try:
            result=solve_fixed_k(edges,len(baseline));r=audit_solution(edges,baseline,result)
        except Exception as exc:
            write(out/'blocking_failure.json',dict(pair_id=h['pair_id'],index=index,reason=repr(exc),wall_seconds=time.monotonic()-begin));raise
        rows.append(dict(index=index,pair_id=h['pair_id'],**r))
        if (index+1)%200==0:print('audited',index+1,flush=True)
    write(out/'audit.json',dict(pairs=952,all_passed=True,wall_seconds=time.monotonic()-begin,rows=rows,source='historical raw edge graph; cache-only feasibility/solver audit, NOT deployment cost',provenance=provenance(a,spec,p,revision)))


def evaluate(a,spec,p,cfg,state,revision):
    out=Path(a.output);(out/'pairs').mkdir();ds=AffinePairs256(p['data_root'],Path(p['source_root'])/p['validation_plan'],split='val',preload=False)
    assert len(ds)==952
    indices=[json.loads((Path(p['source_root'])/p['subsets']).read_text())['timing_indices'][0]] if a.command=='smoke1' else json.loads((Path(p['source_root'])/p['subsets']).read_text())['timing_indices'] if a.command=='check24' else list(range(952))
    model=base.build('B',p,cfg,state,a.device,'normal');before={k:v.clone() for k,v in model.state_dict().items()};evs={k:[] for k in ['normal_B','fixed_K']};begin=time.monotonic()
    for it,index in enumerate(indices):
        item=ds[index];data=cpu_input(item);hfile=Path(spec['history_root'])/'full952/pairs'/f'{index:04d}.json.gz';h=read(hfile)
        assert item['pair_id']==h['pair_id']
        with torch.inference_mode(),base.precision(a.device):
            with fixed_k_context('normal_B_capture',profile=True) as normal_capture:normal,fit_B=base.complete(model,data,cfg,a.device,trace=True)
            with fixed_k_context('fixed_k',profile=True) as fixed_capture:new,fit_new=base.complete(model,data,cfg,a.device,trace=True)
        expected=history_edges(h)
        for c in [normal_capture,fixed_capture]:
            assert {(r['source'],r['target']):r for r in c['edges']}=={(r['source'],r['target']):r for r in expected}
            assert c['K']==h['paths']['B']['recovery_counts']['enter_refinement']
            assert c['edge_audit']['invalid_norm_edges']==0
        assert fit_B==h['paths']['B']['estimation']
        for key in ['source','target','coarse_target']:
            assert normal['all_refinement_inputs_and_outputs'][key].float().tolist()==[r[key] for r in h['paths']['B']['points']]
        constraint=audit_solution(fixed_capture['edges'],fixed_capture['baseline_records'],fixed_capture['solution'])
        assert new['counts']['enter_refinement']==constraint['K']
        # First truth access only after both complete inference + final fits.
        matrix=item['A_forward'].numpy();G,_,_=nominal_grid(fixed_capture['packs'],matrix);assert G==set(map(tuple,h['G']))
        probes,truth=fixed_synthetic_probes(matrix,grid=cfg['evaluation']['probe_grid'],optical_mask=item['optical_valid_mask'],sar_aug_mask=item['sar_aug_valid_mask'])
        logs={}
        for name,pred,fit in [('normal_B',normal,fit_B),('fixed_K',new,fit_new)]:
            local=pred['all_refinement_inputs_and_outputs'];log=localized_to_log(local,matrix,G,fit);ev=evaluate_transform(fit['matrix'],probes,truth,cfg['evaluation']['success_thresholds_px'],status=fit['status'])
            if name=='normal_B':assert ev==h['paths']['B']['evaluation']
            selected=fixed_capture['baseline_records'] if name=='normal_B' else fixed_capture['solution'].selected_records
            log.update(estimation=fit,evaluation=ev,selected_records=selected,downstream_counts=pred['counts'],GT_used_for_selection=False,
                       post_refinement_invalid=sum(not x['valid'] for x in log['points']),geometry_nonfinite_or_negative_filtered=sum(x['valid'] and (not np.isfinite(x['member_score']) or x['member_score']<0) for x in log['points']))
            logs[name]=log;evs[name].append(ev)
        record=dict(index=index,pair_id=item['pair_id'],parent_image_id=h['parent_image_id'],A_forward=matrix.tolist(),constraint_audit=constraint,edge_audit=fixed_capture['edge_audit'],paths=logs,
                    normal_K_generation_profile_ms=normal_capture['normal_recovery_for_K_ms'],fixed_K_profile=dict(normal_recovery_for_K_ms=fixed_capture['normal_recovery_for_K_ms'],edge_D2H_and_index_ms=fixed_capture['edge_collection_D2H_and_index_audit_ms'],selected_H2D_ms=fixed_capture['selected_H2D_ms']),
                    history_sha256=sha(hfile),provenance_revision=revision)
        save(out/'pairs'/f'{index:04d}.json.gz',record)
        if (it+1)%100==0 or it+1==len(indices):print('evaluated',it+1,'seconds',time.monotonic()-begin,flush=True)
    assert all(torch.equal(value,model.state_dict()[key]) for key,value in before.items())
    write(out/'run_summary.json',dict(pairs=len(indices),indices=indices,summaries={k:summarize_evaluations(v) for k,v in evs.items()},all_constraints_passed=True,baseline_history_exact=True,parameters_buffers_unchanged=True,wall_seconds=time.monotonic()-begin,production_timing=False,provenance=provenance(a,spec,p,revision)))


def benchmark(a,spec,p,cfg,state,revision):
    if not a.device.startswith('cuda') or os.environ.get('CUDA_VISIBLE_DEVICES')!=a.gpu_uuid:raise ValueError('Explicit CUDA_VISIBLE_DEVICES must equal exclusive GPU UUID')
    base.guard(a.gpu_uuid);model=base.build('B',p,cfg,state,a.device,'normal');ds=AffinePairs256(p['data_root'],Path(p['source_root'])/p['validation_plan'],split='val',preload=False)
    indices=json.loads((Path(p['source_root'])/p['subsets']).read_text())['timing_indices'];data=[cpu_input(ds[i]) for i in indices];rows=[];profiles=[]
    def invoke(item,profile=False):
        context=fixed_k_context('fixed_k',profile=profile) if a.path=='fixed_K' else nullcontext({})
        with context as details:pred,fit=base.complete(model,item,cfg,a.device)
        return pred,fit,details
    for index,item in zip(indices,data):
        base.guard(a.gpu_uuid)
        for _ in range(spec['timing']['warmup']):pred,fit,c=invoke(item);del pred,fit,c
        for repeat in range(spec['timing']['repeats']):
            base.sync(a.device);torch.cuda.reset_peak_memory_stats();start=time.perf_counter();pred,fit,c=invoke(item);base.sync(a.device);elapsed=(time.perf_counter()-start)*1000
            rows.append(dict(index=index,pair_id=item['pair_id'],repeat=repeat,end_to_end_ms=elapsed,peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20,peak_reserved_MiB=torch.cuda.max_memory_reserved()/2**20,
                             process_rss_MiB=rss_mib(),process_highwater_rss_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,final_points=len(pred['source']),fit_status=fit['status']))
            del pred,fit,c
        pred,fit,c=invoke(item,profile=True)
        reference=read(Path(a.reference)/'pairs'/f'{index:04d}.json.gz')['paths'][a.path]
        assert pred['source'].float().tolist()==[x['source'] for x in reference['points'] if x['valid']]
        assert pred['target'].float().tolist()==[x['target'] for x in reference['points'] if x['valid']] and fit==reference['estimation']
        if a.path=='fixed_K':
            # Separate cached-edge Python-allocation profile. Not latency or E2E.
            tracemalloc.start();solve_fixed_k(c['edges'],c['K']);_,py_peak=tracemalloc.get_traced_memory();tracemalloc.stop()
            profiles.append(dict(index=index,pair_id=item['pair_id'],normal_recovery_for_live_K_ms=c['normal_recovery_for_K_ms'],edge_D2H_index_and_audit_ms=c['edge_collection_D2H_and_index_audit_ms'],selector_ms=c['solution'].solve_seconds*1000,selected_H2D_ms=c['selected_H2D_ms'],selector_python_peak_MiB=py_peak/2**20,cache_generation_scope='live normal B recovery is included in full E2E; normal forward also computes common features/CSR/S2',K=c['K'],candidate_edges=len(c['edges']),profile_output_exact=True))
        del pred,fit,c;base.guard(a.gpu_uuid)
    write(Path(a.output)/'timing.json',dict(path=a.path,records=rows,profiles=profiles,summary=dict(pairs=24,measurements=len(rows),median_ms=float(np.median([r['end_to_end_ms'] for r in rows])),p90_ms=float(np.percentile([r['end_to_end_ms'] for r in rows],90)),peak_allocated_MiB=max(r['peak_allocated_MiB'] for r in rows),peak_process_rss_MiB=max(r['process_rss_MiB'] for r in rows),peak_process_highwater_rss_MiB=max(r['process_highwater_rss_MiB'] for r in rows),live_B_for_K_included=True,cached_replay_called_deployable=False),provenance=provenance(a,spec,p,revision)))


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('command',choices=['audit','smoke1','check24','full952','benchmark']);ap.add_argument('--config',default='configs/member_selection_fixed_k_v1.json');ap.add_argument('--output',required=True);ap.add_argument('--device',default='cuda');ap.add_argument('--path',choices=['normal_B','fixed_K'],default='fixed_K');ap.add_argument('--gpu-uuid');ap.add_argument('--reference',default='reports/member_selection_fixed_k_v1/check24')
    a=ap.parse_args();Path(a.output).mkdir(parents=True,exist_ok=False);spec,p,cfg,state,revision=setup(a)
    if a.command=='audit':audit_cached(a,spec,p,revision)
    elif a.command=='benchmark':benchmark(a,spec,p,cfg,state,revision)
    else:evaluate(a,spec,p,cfg,state,revision)

if __name__=='__main__':main()

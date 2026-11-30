"""Frozen A0/A1/B/C evaluation + complete CPU-image-to-affine measurements."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse,hashlib,json,random,subprocess,time
from pathlib import Path
from dataclasses import asdict
import numpy as np
import torch
import cv2
from sglm.t02.data import AffinePairs256
from sglm.external_reference import cpu_input
from sglm.evaluation import estimate_from_correspondences,fixed_synthetic_probes,evaluate_transform,summarize_evaluations
from sglm.diagnostics import coverage
from sglm.experiment_io import require_exclusive_gpu
from sglm.m1.minimal_pipeline import FrozenRecoveryMatcher
from sglm.m1.recovery import RecoveryConfig
from sglm.m1.semantic import ImageBinding,image_content_hashes

PATHS=('A0','A1','B','C')
TENSOR_KEYS=['source','target','score','coarse_source','coarse_target','source_member_ids','target_member_ids',
    'source_representative_ids','target_representative_ids','representative_scores','member_scores','refined_valid','association_ids',
    'candidate_domains_source','candidate_domains_target']


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def clean(value):
    if isinstance(value,float):return value if np.isfinite(value) else None
    if isinstance(value,dict):return {k:clean(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [clean(v) for v in value]
    if isinstance(value,np.generic):return clean(value.item())
    return value

def write(path,value):
    with Path(path).open('x') as f:json.dump(clean(value),f,indent=2,allow_nan=False)

def sync(device):
    if device.startswith('cuda'):torch.cuda.synchronize()

def precision(device):
    from contextlib import nullcontext
    return torch.autocast('cuda',dtype=torch.bfloat16) if device.startswith('cuda') else nullcontext()

def source_hashes():
    paths=['sglm/m1/minimal_bucket.py','sglm/m1/recovery.py','sglm/m1/minimal_pipeline.py',
        'scripts/minimal_compress_recover.py','configs/minimal_compress_recover_v1.json','tests/test_minimal_compress_recover.py',
        'sglm/representation_matching.py','sglm/identity.py','sglm/identity_supervision.py','sglm/t02/model.py',
        'sglm/model.py','sglm/evaluation.py','sglm/geometry.py','sglm/t02/data.py']
    return {p:sha(p) for p in paths}

def guard(uuid):
    query=lambda args:subprocess.check_output(['nvidia-smi',*args],text=True)
    require_exclusive_gpu(uuid,query(['--query-compute-apps=gpu_uuid,pid,process_name','--format=csv,noheader']),os.getpid(),query(['--query-gpu=uuid','--format=csv,noheader']).split())


def setup(a):
    p=json.loads(Path(a.config).read_text());root=Path(p['source_root'])
    for key in ['checkpoint','validation_plan','subsets']:
        if sha(root/p[key])!=p[key+'_sha256']:raise ValueError('Frozen artifact hash differs: '+key)
    for name,digest in p['frozen_source_sha256'].items():
        if sha(name)!=digest:raise ValueError('Protected file changed: '+name)
    saved=torch.load(root/p['checkpoint'],map_location='cpu',weights_only=False);cfg=saved['config']
    assert cfg['seed']==p['seed'] and cfg['evaluation']==p['fixed_geometry']
    torch.set_num_threads(p['threads']);torch.manual_seed(p['seed']);np.random.seed(p['seed']);random.seed(p['seed'])
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True;torch.backends.cuda.matmul.allow_tf32=False
    return p,cfg,saved['model']


def provenance(p,cfg,a):
    return dict(config=p,checkpoint_config=cfg,source_sha256=source_hashes(),config_sha256=sha(a.config),
        running_revision=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        command_arguments=vars(a),torch=torch.__version__,cuda=torch.version.cuda,numpy=np.__version__,opencv=cv2.__version__,
        device=torch.cuda.get_device_name() if a.device.startswith('cuda') else 'CPU',
        precision='BF16' if a.device.startswith('cuda') else 'FP32',torch_threads=torch.get_num_threads(),opencv_threads=cv2.getNumThreads(),
        semantic_used=False,trained=False,test_used=False,model_loading_and_disk_excluded_from_timing=True)


def build(path,p,cfg,state,device,mode):
    model=FrozenRecoveryMatcher(cfg,path,mode,RecoveryConfig(**p['recovery'])).to(device).eval().load_frozen_state(state)
    assert all(not q.requires_grad for q in model.parameters())
    return model


def prepare(data,device):
    args=[torch.from_numpy(data['optical'].copy()).permute(2,0,1)[None].float().to(device)/255,
        torch.from_numpy(data['sar'].copy())[None,None].float().to(device)/255,
        torch.from_numpy(data['optical_mask'])[None].to(device),torch.from_numpy(data['sar_mask'])[None].to(device)]
    bindings=tuple(ImageBinding((data['pair_id'],),side,'cpu_uint8/native256/float32_div255/validity-mask-v1',image_content_hashes(image))
        for side,image in zip(['optical','sar'],args[:2]))
    return args,bindings


def complete(model,data,cfg,device,*,profile=False,trace=False):
    sync(device) if profile else None;start=time.perf_counter();args,bindings=prepare(data,device)
    sync(device) if profile else None;prep_ms=(time.perf_counter()-start)*1000
    with precision(device):pred=model(*args,image_bindings=bindings,profile=profile,trace=trace)
    if profile:sync(device)
    start=time.perf_counter()
    arrays=[pred[k].float().cpu().numpy() for k in ['source','target','score']]
    d2h_ms=(time.perf_counter()-start)*1000;start=time.perf_counter()
    fitted=estimate_from_correspondences(*arrays,cfg['evaluation'],seed=cfg['seed'],include_inlier_indices=True)
    geom_ms=(time.perf_counter()-start)*1000
    # Finiteness/score filtering and degeneracy are INSIDE the original solver.
    if profile:pred['stage_ms'].update(preprocessing_H2D_and_identity_hash=prep_ms,coordinates_D2H=d2h_ms,filter_and_affine_geometry=geom_ms)
    return pred,fitted


def error_stats(values):
    v=np.asarray(values,dtype=float)
    return dict(count=len(v),mean_px=float(v.mean()) if len(v) else None,median_px=float(np.median(v)) if len(v) else None,
        p90_px=float(np.percentile(v,90)) if len(v) else None)


def offline_diagnostics(pred,item):
    # Called AFTER all inference and affine fitting, GT never sent back into model.
    source=pred['source'].float().cpu().numpy();target=pred['target'].float().cpu().numpy()
    coarse_source=pred['coarse_source'].float().cpu().numpy();coarse_target=pred['coarse_target'].float().cpu().numpy()
    matrix=item['A_forward'].numpy();truth=source@matrix[:,:2].T+matrix[:,2]
    before_truth=coarse_source@matrix[:,:2].T+matrix[:,2]
    stats=dict(final_point_error=error_stats(np.linalg.norm(target-truth,axis=1)),
        coarse_member_or_anchor_point_error=error_stats(np.linalg.norm(coarse_target-before_truth,axis=1)),
        match_error_scope='all output predictions under nominal affine GT, not only visible or inlier matches',
        source_coverage=coverage(source),target_coverage=coverage(target))
    if 'packs' not in pred:return stats
    po,ps=pred['packs'];ro,rs=po.representation,ps.representation
    ids=torch.where(po.original_valid[0])[0].cpu().numpy();h,w=ro.original_feature_reference.coarse_coordinates.feature_hw
    pixels=np.stack([ids%w,ids//w],-1)*8+3.5;projected=pixels@matrix[:,:2].T+matrix[:,2]
    cells=np.floor((projected+.5)/8).astype(int)
    in_bounds=(projected>=0).all(-1)&(projected<=255).all(-1)&(cells>=0).all(-1)&(cells<32).all(-1)
    target_ids=np.clip(cells[:,1],0,31)*32+np.clip(cells[:,0],0,31)
    valid_target=ps.original_valid[0].cpu().numpy()[target_ids]
    mask=in_bounds&valid_target;original_pairs=np.stack([ids[mask],target_ids[mask]],-1)
    # Identical denominator across A1/B/C: every visible, coarse-valid original source.
    owners=[]
    for pack in [po,ps]:
        owner=np.full(pack.representation.support.original_count,-1,dtype=int)
        mem=pack.members[0].cpu().numpy();valid=pack.member_valid[0].cpu().numpy()
        for group,row in enumerate(mem):owner[row[valid[group]]]=group
        owners.append(owner)
    selected=set(zip(pred['candidate_domains_source'].cpu().tolist(),pred['candidate_domains_target'].cpu().tolist()))
    domain_hits=sum((owners[0][u],owners[1][v]) in selected for u,v in original_pairs.tolist())
    recovered=set(zip(pred['source_member_ids'].cpu().tolist(),pred['target_member_ids'].cpu().tolist())) if pred['path']!='C' else set()
    recovered_hits=sum((int(u),int(v)) in recovered for u,v in original_pairs.tolist())
    # Also count before refinement filtering; diagnose member/refinement failures separately.
    all_local=pred.get('all_refinement_inputs_and_outputs')
    before_recovered=set(zip(all_local['source_member_ids'].cpu().tolist(),all_local['target_member_ids'].cpu().tolist())) if all_local else set()
    before_hits=sum((int(u),int(v)) in before_recovered for u,v in original_pairs.tolist())
    stats.update(support_recall=dict(denominator=len(original_pairs),support_hits=domain_hits,
        support_recall=domain_hits/len(original_pairs) if len(original_pairs) else None,
        recovered_member_hits_after_refinement_validity=recovered_hits if pred['path']!='C' else None,
        recovered_member_hits_before_refinement_validity=before_hits if pred['path']!='C' else None,
        rule='fixed original coarse members projected by nominal affine to valid target cell; not dense physical correspondence ground truth'),
        member_recovery_retention=pred['counts']['final_pairs']/pred['counts']['support_candidates_admitted'] if pred['counts']['support_candidates_admitted'] else None,
        missed_coarse_support_members=len(original_pairs)-domain_hits,
        missed_members_within_selected_support=domain_hits-before_hits if pred['path']!='C' else None,
        recovered_members_rejected_by_refinement=before_hits-recovered_hits if pred['path']!='C' else None)
    return stats


def serialize_prediction(pred):
    return dict(matches={key:clean(pred[key].detach().cpu().tolist()) for key in TENSOR_KEYS},
        counts=pred['counts'],rejection_reasons=pred['rejection_reasons'],incomplete_diagnostic=pred['incomplete_diagnostic'],
        image_bindings=[asdict(b) for b in pred['image_bindings']],
        score_definition='historical representative probability' if pred['path']=='A0' else 'representative probability; diagnostic anchor-only' if pred['path']=='C' else 'raw original normalized-member dot similarity, no product with representative confidence')


def evaluate(p,cfg,state,a):
    root=Path(p['source_root']);ds=AffinePairs256(p['data_root'],root/p['validation_plan'],split='val',preload=False)
    assert len(ds)==952
    indices=json.loads((root/p['subsets']).read_text())['timing_indices'] if a.command=='check24' else list(range(952))
    history={r['pair_id']:r for r in json.loads((root/p['historical_results']).read_text())['pairs']}
    # No formal timing here: four models coexist ONLY for paired correctness/evaluation.
    models={path:build(path,p,cfg,state,a.device,a.check_mode) for path in PATHS}
    records={path:[] for path in PATHS};start=time.monotonic();path_deltas=[]
    for index in indices:
        item=ds[index];data=cpu_input(item);preds={};fits={}
        with torch.inference_mode():
            for path,model in models.items():preds[path],fits[path]=complete(model,data,cfg,a.device,trace=True)
        # Zero-tolerance comparison except explicitly changed score meanings.
        baseline=preds['A0'];identity=preds['A1']
        points_equal=all(torch.equal(baseline[key],identity[key]) for key in ['source','target','coarse_target','source_member_ids','target_member_ids'])
        rep_scores_equal=torch.equal(baseline['score'],identity['representative_scores'])
        history_equal=fits['A0']['matrix']==history[item['pair_id']]['estimation']['matrix']
        if a.device.startswith('cuda') and not history_equal:raise AssertionError('Historical BF16 A0 matrix differs')
        if not points_equal or not rep_scores_equal:raise AssertionError('A0/A1 point/representative-score regression failed')
        if fits['A0']!=fits['A1']:raise AssertionError('A0/A1 geometry changed; explain before full evaluation')
        assert torch.equal(preds['B']['candidate_domains_source'],preds['C']['candidate_domains_source'])
        assert torch.equal(preds['B']['candidate_domains_target'],preds['C']['candidate_domains_target'])
        path_deltas.append(dict(pair_id=item['pair_id'],A0_A1_points_IDs_exact=points_equal,representative_scores_exact=rep_scores_equal,
            matrices_exact=True,historical_A0_matrix_exact=history_equal,A1_score_is_member_similarity=True,B_C_candidate_domains_exact=True))
        # Ground truth is read only below AFTER each prediction and geometry fit.
        probes,truth=fixed_synthetic_probes(item['A_forward'].numpy(),grid=cfg['evaluation']['probe_grid'],optical_mask=item['optical_valid_mask'],sar_aug_mask=item['sar_aug_valid_mask'])
        for path,pred in preds.items():
            fit=fits[path];ev=evaluate_transform(fit['matrix'],probes,truth,cfg['evaluation']['success_thresholds_px'],status=fit['status'])
            diag=offline_diagnostics(pred,item)
            rec=dict(index=index,pair_id=item['pair_id'],path=path,estimation=fit,evaluation=ev,diagnostics=diag,**serialize_prediction(pred))
            if path=='A0' and a.device.startswith('cuda') and ev!=history[item['pair_id']]['evaluation']:raise AssertionError('Historical metric changed')
            records[path].append(rec)
        if (len(path_deltas)%100)==0:print('evaluated all four paths',len(path_deltas),flush=True)
        del preds,fits
    summaries={}
    for path,rows in records.items():
        errors=[r['evaluation']['rmse_px'] for r in rows if r['evaluation']['solved']]
        reasons={}
        for r in rows:reasons[r['estimation']['status']]=reasons.get(r['estimation']['status'],0)+1
        summaries[path]=dict(**summarize_evaluations([r['evaluation'] for r in rows]),
            solved_p90_rmse_px=float(np.percentile(errors,90)) if errors else None,
            median_matches=float(np.median([r['counts']['final_pairs'] for r in rows])),
            mean_matches=float(np.mean([r['counts']['final_pairs'] for r in rows])),
            mean_member_comparisons=float(np.mean([r['counts']['actual_local_correlation_elements'] for r in rows])),
            mean_candidate_domains=float(np.mean([r['counts']['support_candidates_admitted'] for r in rows])),
            fit_status_counts=reasons,incomplete_anchor_diagnostic=path=='C',
            quantile_scope='all solved pairs, including RMSE beyond success thresholds; failures retained in all pair denominators')
        write(Path(a.output)/(path+'_pairs.json'),dict(summary=summaries[path],pairs=rows,provenance=provenance(p,cfg,a)))
    for path,model in models.items():assert all(not q.requires_grad and q.grad is None for q in model.parameters())
    write(Path(a.output)/'summary.json',dict(summaries=summaries,reproduction=path_deltas,pairs=len(indices),
        wall_seconds=time.monotonic()-start,formal_timing=False,provenance=provenance(p,cfg,a)))
    print(json.dumps(summaries,indent=2),flush=True)


def benchmark(p,cfg,state,a):
    if not a.device.startswith('cuda') or not a.gpu_uuid or os.environ.get('CUDA_VISIBLE_DEVICES')!=a.gpu_uuid:raise ValueError('Explicit exclusive GPU UUID must equal CUDA_VISIBLE_DEVICES')
    guard(a.gpu_uuid);model=build(a.path,p,cfg,state,a.device,a.check_mode)
    assert str(torch.cuda.get_device_properties(0).uuid).removeprefix('GPU-')==a.gpu_uuid.removeprefix('GPU-')
    root=Path(p['source_root']);ds=AffinePairs256(p['data_root'],root/p['validation_plan'],split='val',preload=False)
    indices=json.loads((root/p['subsets']).read_text())['timing_indices'];inputs=[cpu_input(ds[i]) for i in indices]
    rows=[];profiles=[];spec=p['timing']
    for index,data in zip(indices,inputs):
        guard(a.gpu_uuid)
        for _ in range(spec['warmup']):
            pred,fit=complete(model,data,cfg,a.device);del pred,fit
        for repeat in range(spec['repeats']):
            sync(a.device);torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
            pred,fit=complete(model,data,cfg,a.device)
            sync(a.device);ms=(time.perf_counter()-start)*1000
            rows.append(dict(index=index,pair_id=data['pair_id'],repeat=repeat,latency_ms=ms,
                peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20,peak_reserved_MiB=torch.cuda.max_memory_reserved()/2**20,
                matches=pred['counts']['final_pairs'],fit_status=fit['status'],inliers=fit['inliers'],counts=pred['counts']))
            del pred,fit
        pred,fit=complete(model,data,cfg,a.device,profile=True)
        # The staged A0 decomposition must reproduce the original predict path.
        normal_pred,normal_fit=complete(model,data,cfg,a.device)
        assert all(torch.equal(pred[k],normal_pred[k]) for k in ['source','target','score']) and fit==normal_fit
        profiles.append(dict(index=index,pair_id=data['pair_id'],stage_ms=pred['stage_ms'],counts=pred['counts'],
            final_status=fit['status'],stage_call_matches_primary_output_exact=True))
        del pred,fit,normal_pred,normal_fit
        guard(a.gpu_uuid)
    summary=dict(path=a.path,check_mode=a.check_mode,pairs=len(indices),measurements=len(rows),
        median_ms=float(np.median([r['latency_ms'] for r in rows])),p90_ms=float(np.percentile([r['latency_ms'] for r in rows],90)),
        peak_allocated_MiB=max(r['peak_allocated_MiB'] for r in rows),peak_reserved_MiB=max(r['peak_reserved_MiB'] for r in rows),
        full_CPU_uint8_to_affine=True,warmup=spec['warmup'],repeats=spec['repeats'],fresh_single_model_process=True,
        hardware=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,name,driver_version','--format=csv,noheader'],text=True),
        input_hashes=[dict(pair_id=d['pair_id'],optical=hashlib.sha256(d['optical'].tobytes()).hexdigest(),sar=hashlib.sha256(d['sar'].tobytes()).hexdigest(),
            optical_mask=hashlib.sha256(d['optical_mask'].tobytes()).hexdigest(),sar_mask=hashlib.sha256(d['sar_mask'].tobytes()).hexdigest()) for d in inputs],
        stage_scope='separate synchronized decomposition; never sum stage medians as total',
        A0_stage_scope='isolated full-budget UniformB0 helpers exact to historical B0 predict; primary total uses original B0 predict')
    write(Path(a.output)/'timing.json',dict(summary=summary,records=rows,profiles=profiles,provenance=provenance(p,cfg,a)))
    print(json.dumps({k:v for k,v in summary.items() if k not in ['hardware','input_hashes']},indent=2),flush=True)


def predict(p,cfg,state,a):
    from sglm.data import _read_patch
    if not a.optical or not a.sar:raise ValueError('--optical and --sar required')
    o=_read_patch(Path(a.optical),True);s=_read_patch(Path(a.sar),False)
    if o.shape!=(256,256,3) or s.shape!=(256,256):raise ValueError('Native 256 matcher only; no silent image resize')
    def mask(path):
        if path is None:return np.ones((256,256),bool)
        m=cv2.imread(path,cv2.IMREAD_GRAYSCALE)
        if m is None or m.shape!=(256,256):raise ValueError('Invalid image validity mask')
        return m>0
    data=dict(pair_id=a.sample_id,optical=o,sar=s,optical_mask=mask(a.optical_mask),sar_mask=mask(a.sar_mask))
    model=build(a.path,p,cfg,state,a.device,a.check_mode);pred,fit=complete(model,data,cfg,a.device,profile=True)
    write(Path(a.output)/'prediction.json',dict(estimation=fit,stage_ms=pred['stage_ms'],**serialize_prediction(pred),provenance=provenance(p,cfg,a)))
    print(json.dumps(fit),flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('command',choices=['check24','evaluate','benchmark','predict'])
    ap.add_argument('--config',default='configs/minimal_compress_recover_v1.json');ap.add_argument('--output',required=True)
    ap.add_argument('--device',default='cuda');ap.add_argument('--path',choices=PATHS,default='B');ap.add_argument('--check-mode',choices=['normal','strict'],default='normal')
    ap.add_argument('--gpu-uuid');ap.add_argument('--optical');ap.add_argument('--sar');ap.add_argument('--optical-mask');ap.add_argument('--sar-mask');ap.add_argument('--sample-id',default='external_single_pair')
    a=ap.parse_args();Path(a.output).mkdir(parents=True,exist_ok=False);p,cfg,state=setup(a)
    if a.command in ['check24','evaluate']:evaluate(p,cfg,state,a)
    elif a.command=='benchmark':benchmark(p,cfg,state,a)
    else:predict(p,cfg,state,a)

if __name__=='__main__':main()

"""Bounded foundation checks; outputs are exclusive-create and never overwrite history."""
import argparse
from contextlib import nullcontext
import hashlib
import json
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
from pathlib import Path
import random
import subprocess
import time
import numpy as np
import torch
import cv2
from sglm.identity import IdentityMatcher
from sglm.t02.model import B0Full
from sglm.t02.data import AffinePairs256
from sglm.t02.loss import b0_loss
from sglm.t03.data import FullAffinePairs256
from sglm.diagnostics import coverage,bn_snapshot,bn_unchanged
from sglm.evaluation import (estimate_from_correspondences,fixed_synthetic_probes,
    evaluate_transform,summarize_evaluations)
from sglm.external_reference import cpu_input
from sglm.experiment_io import require_exclusive_gpu

KEYS=('optical','sar_aug','optical_valid_mask','sar_aug_valid_mask')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path,value):
    with Path(path).open('x') as f:
        json.dump(value,f,indent=2,allow_nan=False)


def source_hashes():
    paths=['sglm/identity.py','scripts/identity_foundation.py','tests/test_identity.py',
        'configs/identity_foundation_v1.json','sglm/t02/model.py','sglm/t02/loss.py','sglm/t05.py',
        'sglm/model.py','sglm/evaluation.py','sglm/geometry.py','sglm/t02/data.py','sglm/t03/data.py']
    return {p:sha(p) for p in paths}


def setup(a):
    p=json.loads(Path(a.config).read_text())
    if a.source_root:p['source_root']=a.source_root
    if a.root:p['data_root']=a.root
    root=Path(p['source_root'])
    for key in ['checkpoint','validation_plan','subsets','training_plan']:
        if sha(root/p[key])!=p[key+'_sha256']:
            raise ValueError('Frozen artifact hash changed: '+key)
    saved=torch.load(root/p['checkpoint'],map_location='cpu',weights_only=False)
    cfg=saved['config']
    if cfg['seed']!=p['seed']:raise ValueError('Seed mismatch')
    torch.set_num_threads(p['threads']);torch.manual_seed(p['seed']);np.random.seed(p['seed']);random.seed(p['seed'])
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False
    model=(B0Full(cfg) if a.method=='legacy' else IdentityMatcher(cfg)).to(a.device)
    model.load_state_dict(saved['model'],strict=True);model.eval()
    return p,cfg,model


def precision(device):
    return torch.autocast('cuda',dtype=torch.bfloat16) if device.startswith('cuda') else nullcontext()


def args_for(item,device):
    return [item[k][None].to(device) for k in KEYS]


def arrays(pred):
    return [pred[k].float().cpu().numpy() for k in ('source','target','score')]


def fit(pred,cfg):
    return estimate_from_correspondences(*arrays(pred),cfg['evaluation'],seed=cfg['seed'],include_inlier_indices=True)


def provenance(p,cfg,a):
    return dict(protocol=p,checkpoint_config=cfg,source_sha256=source_hashes(),
        input_artifact_sha256={k:sha(Path(p['source_root'])/p[k]) for k in ['checkpoint','validation_plan','training_plan','subsets','historical_validation']},
        git_revision=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        git_diff_sha256=hashlib.sha256(subprocess.check_output(['git','diff','HEAD'])).hexdigest(),
        command_arguments=vars(a),torch=torch.__version__,cuda=torch.version.cuda,opencv=cv2.__version__,
        device=torch.cuda.get_device_name() if a.device.startswith('cuda') else 'CPU',
        actual_precision='bf16' if a.device.startswith('cuda') else 'fp32',test_used=False)


@torch.inference_mode()
def evaluate(p,cfg,model,a):
    root=Path(p['source_root'])
    ds=AffinePairs256(p['data_root'],root/p['validation_plan'],split='val',preload=False)
    assert len(ds)==952
    indices=json.loads((root/p['subsets']).read_text())['timing_indices'] if a.mode=='check' else list(range(len(ds)))
    old={r['pair_id']:r for r in json.loads((root/p['historical_validation']).read_text())['pairs']}
    legacy=B0Full(cfg).to(a.device).eval();legacy.load_state_dict(model.state_dict(),strict=True)
    before=bn_snapshot(model);records=[];begin=time.monotonic()
    for index in indices:
        item=ds[index];args=args_for(item,a.device)
        with precision(a.device):
            pred=model.predict(*args)[0];ref=legacy.predict(*args)[0];repeat=model.predict(*args)[0] if a.mode=='check' else pred
        exact=all(torch.equal(pred[k],ref[k]) and torch.equal(pred[k],repeat[k]) for k in ('source','target','score','coarse_target'))
        if not exact:raise AssertionError('Prediction mismatch: '+item['pair_id'])
        estimate=fit(pred,cfg);reference_fit=fit(ref,cfg)
        if estimate!=reference_fit:raise AssertionError('Geometry mismatch')
        # GT first read here, AFTER predictions AND fit. No model/solver call below.
        probes,truth=fixed_synthetic_probes(item['A_forward'].numpy(),grid=cfg['evaluation']['probe_grid'],
            optical_mask=item['optical_valid_mask'],sar_aug_mask=item['sar_aug_valid_mask'])
        ev=evaluate_transform(estimate['matrix'],probes,truth,cfg['evaluation']['success_thresholds_px'],status=estimate['status'])
        historical=old[item['pair_id']]
        history_equal=(estimate['matrix']==historical['estimation']['matrix'] and ev==historical['evaluation'])
        if a.device.startswith('cuda') and not history_equal:raise AssertionError('Historical BF16 mismatch')
        src,tgt,_=arrays(pred);ii=estimate['inlier_indices']
        records.append(dict(index=index,pair_id=item['pair_id'],bitwise_equal=True,repeat_equal=True if a.mode=='check' else None,
            historical_exact=history_equal,matches=len(src),attempted=pred['attempted_refinements'],estimation=estimate,evaluation=ev,
            source_coverage=coverage(src),target_coverage=coverage(tgt),
            inlier_source_coverage=coverage(src[ii]),inlier_target_coverage=coverage(tgt[ii])))
        if len(records)%100==0:print('evaluated',len(records),flush=True)
    assert bn_unchanged(before,model)
    summary=summarize_evaluations([r['evaluation'] for r in records])
    errors=[r['evaluation']['rmse_px'] for r in records if r['evaluation']['solved']]
    summary.update(solved_p90_rmse_px=float(np.percentile(errors,90)) if errors else None,
        fit_successes=sum(r['estimation']['success'] for r in records),fit_failures=sum(not r['estimation']['success'] for r in records),
        matches_median=float(np.median([r['matches'] for r in records])),matches_mean=float(np.mean([r['matches'] for r in records])),
        median_source_hull_fraction=float(np.median([r['source_coverage']['hull_area_fraction'] for r in records])),
        median_source_4x4_occupied=float(np.median([r['source_coverage']['grid_4x4_occupied'] for r in records])),
        all_predictions_bitwise_equal=True,all_historical_exact=all(r['historical_exact'] for r in records),
        BN_unchanged=True,wall_seconds=time.monotonic()-begin,formal_timing=False,
        quantile_scope='all solved image pairs, including RMSE>=5; not only SR successes',
        subset='original frozen 24 timing indices; smoke only' if a.mode=='check' else 'all original 952 validation pairs')
    result=dict(summary=summary,pairs=records,provenance=provenance(p,cfg,a))
    write(Path(a.output)/'evaluation.json',result);print(json.dumps(summary,indent=2),flush=True)


def benchmark(p,cfg,model,a):
    if not a.device.startswith('cuda') or not a.gpu_uuid:raise ValueError('CUDA and explicit GPU UUID required')
    spec=p['timing']
    def query(options):
        return subprocess.check_output(['nvidia-smi',*options],text=True)
    def guard():
        require_exclusive_gpu(a.gpu_uuid,query(['--query-compute-apps=gpu_uuid,pid,process_name','--format=csv,noheader']),os.getpid(),query(['--query-gpu=uuid','--format=csv,noheader']).split())
        if str(torch.cuda.get_device_properties(0).uuid).removeprefix('GPU-') != a.gpu_uuid.removeprefix('GPU-'):
            raise ValueError('CUDA_VISIBLE_DEVICES does not match requested exclusive GPU')
    guard()
    assert not any(m.training or m._forward_hooks or m._forward_pre_hooks for m in model.modules())
    root=Path(p['source_root']);ds=AffinePairs256(p['data_root'],root/p['validation_plan'],split='val',preload=False)
    indices=json.loads((root/p['subsets']).read_text())['timing_indices']
    assert len(indices)==24
    inputs=[(i,cpu_input(ds[i])) for i in indices];records=[];hashes=[]
    hardware=query(['--query-gpu=index,uuid,name,driver_version,memory.used,utilization.gpu','--format=csv,noheader'])
    @torch.inference_mode()
    def complete(data):
        # Same CPU uint8 -> tensor normalization/H2D boundary as existing scripts.
        args=[torch.from_numpy(data['optical'].copy()).permute(2,0,1)[None].float().to(a.device)/255,
            torch.from_numpy(data['sar'].copy())[None,None].float().to(a.device)/255,
            torch.from_numpy(data['optical_mask'])[None].to(a.device),torch.from_numpy(data['sar_mask'])[None].to(a.device)]
        with precision(a.device):pred=model.predict(*args)[0]
        fitted=estimate_from_correspondences(*arrays(pred),cfg['evaluation'],seed=cfg['seed'])
        return dict(matches=fitted['matches'],status=fitted['status'],inliers=fitted['inliers'])
    for index,data in inputs:
        guard();h=hashlib.sha256()
        for k in ('optical','sar','optical_mask','sar_mask'):h.update(k.encode());h.update(data[k].tobytes())
        hashes.append(dict(index=index,pair_id=data['pair_id'],sha256=h.hexdigest()))
        for _ in range(spec['warmup_per_pair']):complete(data)
        for repeat in range(spec['repeats_per_pair_per_round']):
            torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();begin=time.perf_counter()
            workload=complete(data);torch.cuda.synchronize();ms=(time.perf_counter()-begin)*1000
            records.append(dict(index=index,pair_id=data['pair_id'],repeat=repeat,latency_ms=ms,
                peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20,
                peak_reserved_MiB=torch.cuda.max_memory_reserved()/2**20,**workload))
        guard()
    summary=dict(method=a.method,round=a.round,pairs=24,runs=len(records),
        median_ms=float(np.median([r['latency_ms'] for r in records])),p90_ms=float(np.percentile([r['latency_ms'] for r in records],90)),
        peak_allocated_MiB=max(r['peak_allocated_MiB'] for r in records),peak_reserved_MiB=max(r['peak_reserved_MiB'] for r in records),
        hashes=hashes,protocol=spec,fresh_single_model_process=True,hardware=hardware,exclusive=True,
        torch_threads=torch.get_num_threads(),opencv_threads=cv2.getNumThreads(),gpu_uuid=a.gpu_uuid)
    write(Path(a.output)/'timing.json',dict(summary=summary,records=records,provenance=provenance(p,cfg,a)))
    print(json.dumps({k:v for k,v in summary.items() if k not in ['hashes','hardware','protocol']},indent=2),flush=True)


def train_check(p,cfg,model,a):
    if not 1<=a.steps<=p['training_check']['maximum_allowed_steps']:
        raise ValueError('This entry is a bounded smoke check (1..32 steps), not formal training')
    root=Path(p['source_root']);plan=json.loads((root/p['training_plan']).read_text())
    assert len(plan['train'])==7912 and len(plan['val'])==952
    assert not ({s['pair_id'] for s in plan['train']} & {s['pair_id'] for s in plan['val']})
    ds=FullAffinePairs256(p['data_root'],plan,'train',cfg)
    training=cfg['training'];model.train();initial={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    optimizer=torch.optim.AdamW(model.parameters(),lr=training['learning_rate'],weight_decay=training['weight_decay'])
    records=[];bs=p['training_check']['batch_size']
    for step in range(a.steps):
        # Fixed first four train images, explicit presentation token; no validation access.
        items=[ds[(i,step*bs+i)] for i in range(bs)]
        batch={k:torch.stack([x[k] for x in items]).to(a.device) for k in (*KEYS,'A_forward')}
        optimizer.zero_grad(set_to_none=True)
        with precision(a.device):
            output=model(*[batch[k] for k in KEYS]);loss,details=b0_loss(model,output,batch,cfg,step)
        if not torch.isfinite(loss):raise AssertionError('Nonfinite loss')
        loss.backward();gradients={}
        for name,param in model.named_parameters():
            if param.grad is None or not torch.isfinite(param.grad).all():raise AssertionError('Invalid gradient '+name)
            gradients[name]=dict(norm=float(param.grad.float().norm()),nonzero=int(torch.count_nonzero(param.grad)))
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),training['gradient_clip_norm'])
        optimizer.step()
        if not all(torch.isfinite(v).all() for v in model.state_dict().values()):raise AssertionError('Nonfinite state')
        records.append(dict(step=step,loss=float(loss.detach()),gradient_norm=float(norm),gradients=gradients,
            pair_ids=[x['pair_id'] for x in items],draw_tokens=[x['draw_token'] for x in items],
            augmentation_seeds=[x['augmentation_seed'] for x in items],matrices=batch['A_forward'].cpu().tolist(),details=details))
    changed=[name for name,param in model.named_parameters() if not torch.equal(initial[name],param.detach().cpu())]
    assert changed
    torch.save(dict(model=model.state_dict(),optimizer=optimizer.state_dict(),config=cfg,steps=a.steps,
        source_checkpoint_sha256=p['checkpoint_sha256'],training_plan_sha256=p['training_plan_sha256'],
        rng=dict(torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all(),numpy=np.random.get_state(),python=random.getstate()),
        purpose='disposable train-only gradient smoke; never used for reported validation'),Path(a.output)/'smoke.pt')
    write(Path(a.output)/'training.json',dict(passed=True,steps=a.steps,changed_parameters=changed,records=records,provenance=provenance(p,cfg,a)))
    print('train-only smoke passed:',a.steps,'steps,',len(changed),'parameters updated',flush=True)


@torch.inference_mode()
def predict(p,cfg,model,a):
    if not a.optical or not a.sar:raise ValueError('--optical/--sar required')
    from sglm.data import _read_patch
    optical=_read_patch(Path(a.optical),True);sar=_read_patch(Path(a.sar),False)
    if optical.shape!=(256,256,3) or sar.shape!=(256,256):raise ValueError('Native 256 inputs only; no silent resize')
    def mask(path):
        if path is None:return np.ones((256,256),dtype=bool)
        m=cv2.imread(path,cv2.IMREAD_GRAYSCALE)
        if m is None or m.shape!=(256,256):raise ValueError('Invalid mask')
        return m>0
    args=[torch.from_numpy(optical.copy()).permute(2,0,1)[None].float().to(a.device)/255,
        torch.from_numpy(sar.copy())[None,None].float().to(a.device)/255,
        torch.from_numpy(mask(a.optical_mask))[None].to(a.device),torch.from_numpy(mask(a.sar_mask))[None].to(a.device)]
    with precision(a.device):pred=model.predict(*args)[0]
    estimated=fit(pred,cfg)
    # Each match keeps the representative association provenance; no GT argument.
    keys=['source','target','score','coarse_target','source_representative_ids','target_representative_ids','association_ids']
    write(Path(a.output)/'prediction.json',dict(estimation=estimated,
        matches={k:pred[k].cpu().tolist() for k in keys},provenance=provenance(p,cfg,a)))
    print(json.dumps(estimated),flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('mode',choices=['check','evaluate','benchmark','train-check','predict'])
    ap.add_argument('--config',default='configs/identity_foundation_v1.json')
    ap.add_argument('--source-root');ap.add_argument('--root');ap.add_argument('--output',required=True)
    ap.add_argument('--device',default='cuda');ap.add_argument('--method',choices=['legacy','identity'],default='identity')
    ap.add_argument('--gpu-uuid');ap.add_argument('--round',type=int,choices=[1,2,3],default=1)
    ap.add_argument('--steps',type=int,default=2)
    ap.add_argument('--optical');ap.add_argument('--sar');ap.add_argument('--optical-mask');ap.add_argument('--sar-mask')
    a=ap.parse_args()
    if a.method=='legacy' and a.mode!='benchmark':raise ValueError('Legacy method only for paired benchmarks')
    if a.mode=='benchmark' and (not a.gpu_uuid or os.environ.get('CUDA_VISIBLE_DEVICES')!=a.gpu_uuid):
        raise ValueError('Set CUDA_VISIBLE_DEVICES to --gpu-uuid before starting this fresh process')
    Path(a.output).mkdir(parents=True,exist_ok=False)
    p,cfg,model=setup(a)
    if a.mode in ['check','evaluate']:evaluate(p,cfg,model,a)
    elif a.mode=='benchmark':benchmark(p,cfg,model,a)
    elif a.mode=='train-check':train_check(p,cfg,model,a)
    else:predict(p,cfg,model,a)


if __name__=='__main__':main()

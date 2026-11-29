"""v2 regression/timing/identity-bridge checks; frozen v1 runner is untouched."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse,hashlib,json,random,subprocess,time
from pathlib import Path
import numpy as np
import torch
import cv2
from scripts.identity_foundation import sha,write,precision,args_for,arrays,fit
from sglm.identity import IdentityMatcher
from sglm.representation_matching import RepresentationMatcher
from sglm.identity_supervision import identity_interface_loss
from sglm.t02.model import B0Full
from sglm.t02.loss import b0_loss
from sglm.t02.data import AffinePairs256
from sglm.t03.data import FullAffinePairs256
from sglm.diagnostics import bn_snapshot,bn_unchanged,coverage
from sglm.evaluation import (estimate_from_correspondences,fixed_synthetic_probes,evaluate_transform,summarize_evaluations)
from sglm.external_reference import cpu_input
from sglm.experiment_io import require_exclusive_gpu

METHODS=('legacy','frozen','strict','normal')
KEYS=('optical','sar_aug','optical_valid_mask','sar_aug_valid_mask')


def hashes():
    files=['sglm/representation_matching.py','sglm/identity_supervision.py','tests/test_representation_matching.py',
        'scripts/representation_pipeline_v2.py','configs/representation_pipeline_v2.json','sglm/identity.py',
        'sglm/t02/loss.py','sglm/t02/model.py','sglm/t05.py','sglm/model.py','sglm/evaluation.py','sglm/geometry.py']
    return {f:sha(f) for f in files}


def build(method,cfg,state,device):
    if method=='legacy':model=B0Full(cfg)
    elif method=='frozen':model=IdentityMatcher(cfg)
    else:model=RepresentationMatcher(cfg,check_mode=method)
    model.load_state_dict(state,strict=True)
    return model.to(device).eval()


def setup(a):
    p=json.loads(Path(a.config).read_text());root=Path(p['source_root'])
    for key in ['checkpoint','validation_plan','training_plan','subsets']:
        assert sha(root/p[key])==p[key+'_sha256'],key
    for f,digest in p['frozen_source_sha256'].items():assert sha(f)==digest,f
    saved=torch.load(root/p['checkpoint'],map_location='cpu',weights_only=False)
    cfg=saved['config'];torch.set_num_threads(p['threads']);torch.manual_seed(p['seed'])
    np.random.seed(p['seed']);random.seed(p['seed'])
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True;torch.backends.cuda.matmul.allow_tf32=False
    return p,cfg,saved['model']


def provenance(p,cfg,a):
    return dict(protocol=p,checkpoint_config=cfg,source_sha256=hashes(),
        git_revision=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        input_artifact_sha256={k:sha(Path(p['source_root'])/p[k]) for k in ['checkpoint','validation_plan','training_plan','subsets','historical_validation']},
        arguments=vars(a),torch=torch.__version__,cuda=torch.version.cuda,opencv=cv2.__version__,numpy=np.__version__,
        environment={k:os.environ.get(k) for k in ['CUDA_VISIBLE_DEVICES','OMP_NUM_THREADS','CUBLAS_WORKSPACE_CONFIG']},
        test_used=False,compressed_training=False)


@torch.inference_mode()
def evaluate(p,cfg,state,a):
    models={m:build(m,cfg,state,a.device) for m in METHODS}
    snapshots={m:bn_snapshot(model) for m,model in models.items()}
    root=Path(p['source_root']);ds=AffinePairs256(p['data_root'],root/p['validation_plan'],split='val',preload=False)
    indices=json.loads((root/p['subsets']).read_text())['timing_indices'] if a.mode=='check' else list(range(len(ds)))
    history={r['pair_id']:r for r in json.loads((root/p['historical_validation']).read_text())['pairs']}
    records=[];begin=time.monotonic()
    for index in indices:
        item=ds[index];args=args_for(item,a.device)
        with precision(a.device):preds={m:model.predict(*args)[0] for m,model in models.items()}
        reference=preds['legacy']
        for method,pred in preds.items():
            assert all(torch.equal(pred[k],reference[k]) for k in ['source','target','score','coarse_target']),method
            if method!='legacy':
                assert all(torch.equal(pred[k],preds['frozen'][k]) for k in ['source_representative_ids','target_representative_ids','association_ids'])
        if a.mode=='check':
            with precision(a.device):repeated=models['normal'].predict(*args)[0]
            assert all(torch.equal(repeated[k],preds['normal'][k]) for k in ['source','target','score','association_ids'])
        fits={m:fit(pred,cfg) for m,pred in preds.items()}
        assert all(f==fits['legacy'] for f in fits.values())
        # GT is used only after predictions and every geometric solve completed.
        probes,truth=fixed_synthetic_probes(item['A_forward'].numpy(),grid=cfg['evaluation']['probe_grid'],optical_mask=item['optical_valid_mask'],sar_aug_mask=item['sar_aug_valid_mask'])
        fitted=fits['legacy'];ev=evaluate_transform(fitted['matrix'],probes,truth,cfg['evaluation']['success_thresholds_px'],status=fitted['status'])
        assert ev==history[item['pair_id']]['evaluation'] and fitted['matrix']==history[item['pair_id']]['estimation']['matrix']
        src,tgt,_=arrays(reference);ii=fitted['inlier_indices']
        records.append(dict(index=index,pair_id=item['pair_id'],all_four_predictions_exact=True,representative_ids_exact=True,
            repeat_exact=True if a.mode=='check' else None,estimation=fitted,evaluation=ev,matches=len(src),
            source_coverage=coverage(src),target_coverage=coverage(tgt),inlier_source_coverage=coverage(src[ii]),inlier_target_coverage=coverage(tgt[ii])))
        if len(records)%100==0:print('evaluated',len(records),flush=True)
    assert all(bn_unchanged(snapshots[m],model) for m,model in models.items())
    errors=[r['evaluation']['rmse_px'] for r in records if r['evaluation']['solved']]
    summary=summarize_evaluations([r['evaluation'] for r in records])
    summary.update(solved_p90_rmse_px=float(np.percentile(errors,90)) if errors else None,
        fit_successes=sum(r['estimation']['success'] for r in records),fit_failures=sum(not r['estimation']['success'] for r in records),
        all_four_predictions_exact=True,all_historical_exact=True,BN_unchanged=True,wall_seconds=time.monotonic()-begin,
        matches_mean=float(np.mean([r['matches'] for r in records])),matches_median=float(np.median([r['matches'] for r in records])),
        quantile_scope='all solved pairs, including RMSE>=5; all failures retained in SR denominator')
    write(Path(a.output)/'evaluation.json',dict(summary=summary,pairs=records,provenance=provenance(p,cfg,a)))
    print(json.dumps(summary,indent=2),flush=True)


def guard(uuid):
    query=lambda options:subprocess.check_output(['nvidia-smi',*options],text=True)
    require_exclusive_gpu(uuid,query(['--query-compute-apps=gpu_uuid,pid,process_name','--format=csv,noheader']),os.getpid(),query(['--query-gpu=uuid','--format=csv,noheader']).split())


def benchmark(p,cfg,state,a):
    guard(a.gpu_uuid);model=build(a.method,cfg,state,a.device)
    assert str(torch.cuda.get_device_properties(0).uuid).removeprefix('GPU-')==a.gpu_uuid.removeprefix('GPU-')
    assert not any(m.training or m._forward_hooks or m._forward_pre_hooks for m in model.modules())
    root=Path(p['source_root']);ds=AffinePairs256(p['data_root'],root/p['validation_plan'],split='val',preload=False)
    indices=json.loads((root/p['subsets']).read_text())['timing_indices'];spec=p['timing']
    inputs=[(i,cpu_input(ds[i])) for i in indices];records=[];input_hashes=[]
    @torch.inference_mode()
    def complete(data):
        args=[torch.from_numpy(data['optical'].copy()).permute(2,0,1)[None].float().to(a.device)/255,
            torch.from_numpy(data['sar'].copy())[None,None].float().to(a.device)/255,
            torch.from_numpy(data['optical_mask'])[None].to(a.device),torch.from_numpy(data['sar_mask'])[None].to(a.device)]
        with precision(a.device):pred=model.predict(*args)[0]
        fitted=estimate_from_correspondences(*arrays(pred),cfg['evaluation'],seed=cfg['seed'])
        return dict(matches=fitted['matches'],inliers=fitted['inliers'],status=fitted['status'])
    for index,data in inputs:
        guard(a.gpu_uuid);h=hashlib.sha256()
        for k in ['optical','sar','optical_mask','sar_mask']:h.update(k.encode());h.update(data[k].tobytes())
        input_hashes.append(dict(index=index,pair_id=data['pair_id'],sha256=h.hexdigest()))
        for _ in range(spec['warmup_per_pair']):complete(data)
        for repeat in range(spec['repeats_per_pair_per_round']):
            torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();begin=time.perf_counter()
            work=complete(data);torch.cuda.synchronize();ms=(time.perf_counter()-begin)*1000
            records.append(dict(index=index,pair_id=data['pair_id'],repeat=repeat,latency_ms=ms,**work,
                peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20,peak_reserved_MiB=torch.cuda.max_memory_reserved()/2**20))
        guard(a.gpu_uuid)
    summary=dict(method=a.method,round=a.round,pairs=len(indices),runs=len(records),input_hashes=input_hashes,
        median_ms=float(np.median([r['latency_ms'] for r in records])),p90_ms=float(np.percentile([r['latency_ms'] for r in records],90)),
        peak_allocated_MiB=max(r['peak_allocated_MiB'] for r in records),peak_reserved_MiB=max(r['peak_reserved_MiB'] for r in records),
        protocol=spec,fresh_single_model_process=True,exclusive=True,torch_threads=torch.get_num_threads(),opencv_threads=cv2.getNumThreads(),
        hardware=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,name,driver_version','--format=csv,noheader'],text=True))
    write(Path(a.output)/'timing.json',dict(summary=summary,records=records,provenance=provenance(p,cfg,a)))
    print(a.method,a.round,summary['median_ms'],summary['p90_ms'],summary['peak_allocated_MiB'],flush=True)


def train_check(p,cfg,state,a):
    model=build('normal',cfg,state,a.device).train();old=build('frozen',cfg,state,a.device).train()
    plan=json.loads((Path(p['source_root'])/p['training_plan']).read_text())
    assert len(plan['train'])==7912 and len(plan['val'])==952
    for key in ['pair_id','optical_sha256','sar_sha256']:
        assert not ({s[key] for s in plan['train']}&{s[key] for s in plan['val']})
    ds=FullAffinePairs256(p['data_root'],plan,'train',cfg);t=cfg['training'];records=[]
    optimizers=[torch.optim.AdamW(m.parameters(),lr=t['learning_rate'],weight_decay=t['weight_decay']) for m in [old,model]]
    for step in range(2):
        items=[ds[(i,step*4+i)] for i in range(4)]
        batch={k:torch.stack([item[k] for item in items]).to(a.device) for k in (*KEYS,'A_forward')}
        losses=[]
        for m,optimizer,loss_fn in zip([old,model],optimizers,[b0_loss,identity_interface_loss]):
            optimizer.zero_grad(set_to_none=True)
            with precision(a.device):output=m(*[batch[k] for k in KEYS]);loss,details=loss_fn(m,output,batch,cfg,step)
            assert torch.isfinite(loss);loss.backward();losses.append(loss.detach())
        assert torch.equal(*losses)
        gradients={}
        for (name,pa),(other,pb) in zip(old.named_parameters(),model.named_parameters()):
            assert name==other and pa.grad is not None and pb.grad is not None
            assert torch.equal(pa.grad,pb.grad) and torch.isfinite(pb.grad).all(),name
            gradients[name]=dict(norm=float(pb.grad.float().norm()),nonzero=int(torch.count_nonzero(pb.grad)))
        for m,optimizer in zip([old,model],optimizers):
            torch.nn.utils.clip_grad_norm_(m.parameters(),t['gradient_clip_norm']);optimizer.step()
        assert all(torch.equal(v,model.state_dict()[k]) for k,v in old.state_dict().items())
        records.append(dict(step=step,loss=float(losses[1]),all_gradients_exact=True,all_updated_states_exact=True,gradients=gradients,
            pair_ids=[x['pair_id'] for x in items],draw_tokens=[x['draw_token'] for x in items],augmentation_seeds=[x['augmentation_seed'] for x in items],
            matrices=batch['A_forward'].cpu().tolist(),details=details))
    write(Path(a.output)/'training.json',dict(passed=True,identity_only=True,compressed_supervision_implemented=False,
        bridge='identity_interface_loss calls model.localize',steps=2,batch=4,records=records,provenance=provenance(p,cfg,a)))
    print('identity interface train check passed; no compressed training',flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('mode',choices=['check','evaluate','benchmark','train-check'])
    ap.add_argument('--config',default='configs/representation_pipeline_v2.json');ap.add_argument('--output',required=True)
    ap.add_argument('--method',choices=METHODS,default='normal');ap.add_argument('--device',default='cuda')
    ap.add_argument('--round',type=int,choices=[1,2,3],default=1);ap.add_argument('--gpu-uuid')
    a=ap.parse_args()
    if a.mode=='benchmark':
        if not a.device.startswith('cuda') or not a.gpu_uuid or os.environ.get('CUDA_VISIBLE_DEVICES')!=a.gpu_uuid:
            raise ValueError('Fresh CUDA process with explicit CUDA_VISIBLE_DEVICES=--gpu-uuid required')
        guard(a.gpu_uuid)
    Path(a.output).mkdir(parents=True,exist_ok=False);p,cfg,state=setup(a)
    if a.mode in ['check','evaluate']:evaluate(p,cfg,state,a)
    elif a.mode=='benchmark':benchmark(p,cfg,state,a)
    else:train_check(p,cfg,state,a)


if __name__=='__main__':main()

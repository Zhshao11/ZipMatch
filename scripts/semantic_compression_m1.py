"""Bounded module-one synthetic training and implementation-cost diagnostics."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse
from dataclasses import asdict,replace
import hashlib,json,random,subprocess,time
from pathlib import Path
import numpy as np
import torch
import cv2
from sglm.t03.data import FullAffinePairs256
from sglm.m1.grid import GridMetadata,align_validity
from sglm.m1.semantic import SemanticSpace,DualBranchProvider,SyntheticProvider,PrecomputedProvider,ImageBinding,image_content_hashes
from sglm.m1.compression import CompressionConfig,LocalCompressor
from sglm.m1.pipeline import ModuleOneConfig,ModuleOneMatcher
from sglm.m1.losses import (bilateral_class_ce,paired_js,embedding_contrast,batch_occupancy_regularizer,embedding_variance_regularizer)
from sglm.m1.diagnostics import semantic_statistics,spatial_shuffle_within_cells
from sglm.m1.training_contract import PairSupport
from sglm.identity import OriginalFeatureReference
from sglm.representation_matching import correlate_representations,associate_representatives
from sglm.experiment_io import require_exclusive_gpu


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path,value):
    with Path(path).open('x') as f:json.dump(value,f,indent=2,allow_nan=False)


def sync(device):
    if device.startswith('cuda'):torch.cuda.synchronize()


def timed(device,fn):
    sync(device);start=time.perf_counter();result=fn();sync(device)
    return result,(time.perf_counter()-start)*1000


def source_hashes(config_path):
    files=sorted(Path('sglm/m1').glob('*.py'))+[Path('tests/test_semantic_compression_m1.py'),Path('tests/test_m1_contract_fixes.py'),Path('scripts/semantic_compression_m1.py'),Path(config_path)]
    return {str(p):sha(p) for p in files}


def provenance(p,a):
    return dict(protocol=p,arguments=vars(a),code_revision=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        source_sha256=source_hashes(a.config),torch=torch.__version__,cuda=torch.version.cuda,numpy=np.__version__,opencv=cv2.__version__,
        device=torch.cuda.get_device_name() if a.device.startswith('cuda') else 'CPU',precision='FP32',
        actual_threads=dict(torch=torch.get_num_threads(),opencv=cv2.getNumThreads()),
        seed=p['seed'],semantic_quality_claim=False,registration_SR_reported=False,compressed_matching_training=False)


def test_space(p,*,explicit=False):
    s=p['semantic_smoke'];k=s['k']
    if not explicit:return SemanticSpace(s['mode'],k,s['space_id'],s['version'],s['initialization'])
    return SemanticSpace('explicit_classes',k,'synthetic-label-loss-fixture','1','random_untrained',
        class_names=tuple('test_label_'+str(i) for i in range(k)),ignore_index=255,label_map=tuple((10+i,i) for i in range(k)))


def provider(p,device,*,explicit=False):
    s=p['semantic_smoke']
    return DualBranchProvider(test_space(p,explicit=explicit),**{k:s[k] for k in
        ['in_channels','hidden','embedding_dim','groups','temperature','prototype_dropout']}).to(device)


def compression_configs(p,path):
    c=p['compression']
    return tuple(CompressionConfig(path,1024 if path=='identity' else c[side+'_budget'],tuple(c['cell_hw']),
        c['lambda_sem'],tuple(c[side+'_uniform_block_hw']),c['epsilon'],c['high_semantic_edge'],c['external_quality_weighting']) for side in ['optical','sar'])


def semantic_train_smoke(p,a):
    spec=p['semantic_gradient_smoke'];steps=spec['steps'];b=spec['batch'];h,w=spec['feature_hw'];n=h*w;k=p['semantic_smoke']['k']
    if steps>5:raise ValueError('Only <=5 synthetic smoke steps authorized in this entry')
    model=provider(p,a.device,explicit=True).train()
    pixel=torch.ones(b,h*4,w*4,dtype=torch.bool,device=a.device);grid=GridMetadata.native(tuple(pixel.shape[-2:]),(h,w));valid=align_validity(pixel,grid)
    x=torch.randn(b,p['semantic_smoke']['in_channels'],h,w,device=a.device)
    y=torch.randn_like(x);labels=(torch.arange(n,device=a.device)%k)[None].expand(b,-1)+10
    ids=torch.arange(n,device=a.device)[None].expand(b,-1);pairs=torch.stack([ids,ids],-1)
    reliable=torch.zeros(b,n,dtype=torch.bool,device=a.device);reliable[:,::2]=True
    negatives=((ids+1)%n)[:,:,None];negative_mask=torch.ones_like(negatives,dtype=torch.bool)
    optimizer=torch.optim.AdamW(model.parameters(),lr=spec['learning_rate']);records=[]
    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        optical=model.forward_single('optical',x,grid,valid);sar=model.forward_single('sar',y,grid,valid)
        supervised=bilateral_class_ce(optical,sar,labels,labels,optical.valid_mask,sar.valid_mask)
        support=PairSupport.synthetic_fixture(optical,sar,pairs,reliable,case_id='explicit_synthetic_smoke_pairs_only')
        js=paired_js(optical,sar,pairs,reliable,support=support)
        contrast=embedding_contrast(optical,sar,pairs,reliable,negatives,negative_mask)
        occupancy=batch_occupancy_regularizer(optical);variance=embedding_variance_regularizer(sar)
        # Fixture weights only, NOT a formal training recommendation.
        loss=supervised.value+js.value+.1*contrast.value+.01*occupancy.value+.01*variance.value
        assert torch.isfinite(loss);loss.backward()
        gradients={}
        for name,param in model.named_parameters():
            if param.grad is None or not bool(torch.isfinite(param.grad).all()):raise AssertionError('Missing/nonfinite semantic gradient '+name)
            gradients[name]=dict(norm=float(param.grad.norm()),nonzero=int(param.grad.count_nonzero()))
        for prefix in ['heads.optical','heads.sar','prototype_bank']:
            assert sum(g['norm'] for name,g in gradients.items() if name.startswith(prefix))>0,prefix
        optimizer.step()
        records.append(dict(step=step,total_loss=float(loss.detach()),
            components={name:dict(value=float(result.value.detach()),effective_count=result.count,statistics=result.statistics)
                for name,result in [('class_ce',supervised),('reliable_pair_js',js),('explicit_contrast',contrast),('batch_occupancy',occupancy),('embedding_variance',variance)]},
            gradients=gradients,optical_diagnostics=semantic_statistics(optical),sar_diagnostics=semantic_statistics(sar)))
    # Empty reliability is a zero-gradient, zero-evidence case, not successful training.
    optimizer.zero_grad(set_to_none=True)
    optical=model.forward_single('optical',x,grid,valid);sar=model.forward_single('sar',y,grid,valid)
    empty=paired_js(optical,sar,pairs,torch.zeros_like(reliable));empty.value.backward()
    assert empty.count==0 and float(empty.value.detach())==0
    saved=model.state_dict();clone=provider(p,a.device,explicit=True);clone.load_state_dict(saved)
    model.eval();clone.eval()
    with torch.no_grad():assert torch.equal(model.forward_single('optical',x,grid,valid).probabilities,clone.forward_single('optical',x,grid,valid).probabilities)
    torch.save(dict(provider=saved,optimizer=optimizer.state_dict(),semantic_space=asdict(model.space),purpose='synthetic_only_not_pretrained_semantics'),Path(a.output)/'synthetic_smoke.pt')
    write(Path(a.output)/'training.json',dict(passed=True,synthetic_only=True,steps=steps,
        parameter_counts=dict(total=sum(z.numel() for z in model.parameters()),optical=sum(z.numel() for z in model.heads['optical'].parameters()),
            sar=sum(z.numel() for z in model.heads['sar'].parameters()),shared_prototype_bank=sum(z.numel() for z in model.prototype_bank.parameters())),
        unique_prototype_state_keys=[name for name in saved if name.endswith('prototypes')],empty_reliability_count=0,checkpoint_reload_exact=True,
        records=records,provenance=provenance(p,a)))
    print('synthetic semantic gradients and checkpoint passed',flush=True)


def _synthetic(grid,mask,k,binding):
    h,w=grid.feature_hw;ids=torch.arange(h*w,device=mask.device)
    classes=((ids%w)//max(1,w//k))%k
    probabilities=torch.nn.functional.one_hot(classes,k).float()[None].expand(len(mask),-1,-1)*mask.flatten(1)[:,:,None]
    space=SemanticSpace('synthetic_test',k,'synthetic-spatial-boundary-fixture','1','synthetic_fixture')
    return SyntheticProvider(space).provide_probabilities(probabilities,grid,mask,binding=binding)


def guard(uuid):
    query=lambda options:subprocess.check_output(['nvidia-smi',*options],text=True)
    require_exclusive_gpu(uuid,query(['--query-compute-apps=gpu_uuid,pid,process_name','--format=csv,noheader']),os.getpid(),query(['--query-gpu=uuid','--format=csv,noheader']).split())


def benchmark(p,a):
    root=Path(p['source_root'])
    assert sha(root/p['checkpoint'])==p['checkpoint_sha256'] and sha(root/p['training_plan'])==p['training_plan_sha256']
    saved=torch.load(root/p['checkpoint'],map_location='cpu',weights_only=False);cfg=saved['config'];spec=p['diagnostic']
    configs=compression_configs(p,a.path);use_semantic=a.path=='semantic'
    semantic_provider=provider(p,a.device).eval() if use_semantic and a.source=='online' else None
    module=ModuleOneMatcher(cfg,ModuleOneConfig(True,*configs),semantic_provider).to(a.device).eval()
    module.matcher.load_state_dict(saved['model'],strict=True)
    ds=FullAffinePairs256(p['data_root'],root/p['training_plan'],'train',cfg)
    records=[];examples=[]
    def tensors(data):
        o,s=data
        return [torch.from_numpy(o.copy()).permute(2,0,1)[None].float().to(a.device)/255,
            torch.from_numpy(s.copy())[None,None].float().to(a.device)/255,
            torch.ones(1,*o.shape[:2],dtype=torch.bool,device=a.device),torch.ones(1,*s.shape[:2],dtype=torch.bool,device=a.device)]
    with torch.inference_mode():
        for index in spec['train_indices']:
            if a.device.startswith('cuda'):guard(a.gpu_uuid)
            data=ds.read_images(index)  # ORIGINAL images, no GT warp/affine read for inference validity.
            inputs=tensors(data);features=module.matcher.encode(*inputs)
            bindings=tuple(ImageBinding((ds.samples[index]['pair_id'],),side,'original_uint8_to_float32_div255/native/v1',
                image_content_hashes(inputs[i])) for i,side in enumerate(['optical','sar']))
            grids=[GridMetadata.native((256,256),tuple(features[side+'_coarse'].shape[-2:])) for side in ['optical','sar']]
            validities=[align_validity(inputs[2+i],grids[i]) for i in range(2)]
            refs=[OriginalFeatureReference(features[side+'_descriptors'],features[side+'_fine'],grids[i].coordinates(inputs[2+i]),
                GridMetadata.native((256,256),tuple(features[side+'_fine'].shape[-2:])).coordinates(inputs[2+i])) for i,side in enumerate(['optical','sar'])]
            precomputed=[_synthetic(grids[i],validities[i].valid_mask,p['semantic_smoke']['k'],bindings[i]) for i in range(2)] if use_semantic and a.source=='precomputed' else [None,None]
            def run():
                if a.source=='online':
                    output=module(*tensors(data),image_bindings=bindings if use_semantic else None)
                    associations=module.associate(output,0)
                else:
                    sem=[PrecomputedProvider(precomputed[i].semantic_space_metadata).provide(precomputed[i],grids[i],validities[i].valid_mask,binding=bindings[i]) for i in range(2)] if use_semantic else [None,None]
                    results=[module.compressors[i](refs[i],validities[i].valid_mask,sem[i]) for i in range(2)]
                    output=correlate_representations(*(r.representation for r in results),module.matcher.log_temperature,module.matcher.no_match)
                    output.update(compression_results=tuple(results),semantic_outputs=tuple(precomputed))
                    associations=module.associate(output,0)
                return output,associations
            for _ in range(spec['warmup']):run()
            for repeat in range(spec['repeats']):
                if a.device.startswith('cuda'):torch.cuda.reset_peak_memory_stats()
                (output,associations),elapsed=timed(a.device,run)
                if a.path=='identity':group_stats=[]
                else:group_stats=[r.statistics for r in output['compression_results']]
                records.append(dict(index=index,pair_id=ds.samples[index]['pair_id'],repeat=repeat,latency_ms=elapsed,
                    correlation_shape=list(output['coarse_correlation'].shape),candidate_edges=len(associations.source_ids),
                    peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20 if a.device.startswith('cuda') else None,
                    peak_reserved_MiB=torch.cuda.max_memory_reserved()/2**20 if a.device.startswith('cuda') else None,
                    stages_from_compressors=[s.get('timing_ms',{}) for s in group_stats]))
                # Do not retain prior tensor graphs/results across timing iterations.
                del output,associations
            # Separate, synchronized stage profile, never sum medians as total latency.
            profile={};current_inputs,profile['preprocess_H2D_ms']=timed(a.device,lambda:tensors(data))
            current_features,profile['backbone_ms']=timed(a.device,lambda:module.matcher.encode(*current_inputs))
            sem=[None,None]
            if use_semantic:
                for i,side in enumerate(['optical','sar']):
                    if a.source=='online':
                        sem[i],profile[side+'_semantic_ms']=timed(a.device,lambda i=i,side=side:semantic_provider.forward_single(side,current_features[side+'_coarse'],grids[i],validities[i],binding=bindings[i]))
                    else:
                        sem[i],profile[side+'_semantic_ms']=timed(a.device,lambda i=i:PrecomputedProvider(precomputed[i].semantic_space_metadata).provide(precomputed[i],grids[i],validities[i].valid_mask,binding=bindings[i]))
            else:profile.update(optical_semantic_ms=0.,sar_semantic_ms=0.)
            results=[]
            for i,side in enumerate(['optical','sar']):
                result,profile[side+'_compressor_total_ms']=timed(a.device,lambda i=i:module.compressors[i](refs[i],validities[i].valid_mask,sem[i]))
                results.append(result)
                profile[side+'_compressor_substages']=result.statistics.get('timing_ms',{})
            output,profile['correlate_ms']=timed(a.device,lambda:correlate_representations(*(r.representation for r in results),module.matcher.log_temperature,module.matcher.no_match))
            associations,profile['decode_ms']=timed(a.device,lambda:associate_representatives(output,0,module.matcher.min_probability,module.matcher.mutual))
            support_hashes=[]
            for result in results:
                digest=hashlib.sha256()
                digest.update(result.representation.support_indices.cpu().numpy().tobytes())
                digest.update(result.representation.support_offsets.cpu().numpy().tobytes())
                support_hashes.append(digest.hexdigest())
            diagnostics=[]
            if use_semantic:
                for i in range(2):
                    base=results[i];shuffled=spatial_shuffle_within_cells(sem[i],configs[i].cell_hw,p['seed'])
                    shuffle=LocalCompressor(configs[i])(refs[i],validities[i].valid_mask,shuffled)
                    zero=LocalCompressor(replace(configs[i],lambda_sem=0))(refs[i],validities[i].valid_mask,sem[i])
                    structure=LocalCompressor(replace(configs[i],mode='structure'))(refs[i],validities[i].valid_mask)
                    assert torch.equal(zero.representation.support_indices,structure.representation.support_indices)
                    assert torch.equal(zero.representation.support_offsets,structure.representation.support_offsets)
                    diagnostics.append(dict(semantic=semantic_statistics(sem[i]),lambda_zero_equals_structure=True,
                        spatial_shuffle_changed_grouping=not torch.equal(base.representation.support_indices,shuffle.representation.support_indices),
                        original_compression=base.statistics))
            examples.append(dict(index=index,pair_id=ds.samples[index]['pair_id'],profile=profile,semantic_diagnostics=diagnostics,
                support_sha256=support_hashes,
                image_bindings=[asdict(binding) for binding in bindings],
                group_size_ranges=[dict(minimum=int(r.group_sizes.min()),maximum=int(r.group_sizes.max())) for r in results],
                validity_source='original_image_extent_no_nodata_default_valid; no SAR brightness or geometric GT',
                image_sha256={key:ds.samples[index][key] for key in ['optical_sha256','sar_sha256']}))
            del output,associations,results
            del result,current_features,current_inputs,sem,features,refs,validities,inputs,precomputed
            if use_semantic:del base,shuffle,zero,structure,shuffled
            if a.device.startswith('cuda'):guard(a.gpu_uuid)
    latencies=[r['latency_ms'] for r in records]
    counts=dict(total=sum(z.numel() for z in semantic_provider.parameters()),optical=sum(z.numel() for z in semantic_provider.heads['optical'].parameters()),
        sar=sum(z.numel() for z in semantic_provider.heads['sar'].parameters()),shared_prototype_bank=sum(z.numel() for z in semantic_provider.prototype_bank.parameters())) if semantic_provider is not None else dict(total=0,optical=0,sar=0,shared_prototype_bank=0)
    summary=dict(path=a.path,source=a.source,measurements=len(records),images=len(examples),median_ms=float(np.median(latencies)),p90_ms=float(np.percentile(latencies,90)),
        peak_allocated_MiB=max(r['peak_allocated_MiB'] for r in records) if a.device.startswith('cuda') else None,semantic_parameter_counts=counts,
        semantic_modules_executed=use_semantic and a.source=='online',
        boundary='CPU original uint8 -> H2D/backbone -> online random semantic heads when semantic path -> compression -> representative association/decode; no fine/geometry' if a.source=='online' else 'cached matching features + precomputed synthetic probabilities when semantic path -> compression -> association/decode; excludes backbone/semantic extraction',
        memory_scope='resident frozen matcher + cached original features/inputs/optional semantic probabilities + active workspaces; fresh process per path/source, warmup then peak reset',
        implementation='CPU float64 heap grouping + device aggregation; explicit CUDA->CPU synchronization; FP32 model/association',
        stage_profile='separate synchronized diagnostic call, not additive stage medians; cached/profile boundaries differ from online total',
        evidence='implementation overhead only, random/synthetic semantics; no semantic quality, SR or end-to-end registration speed claim')
    write(Path(a.output)/'diagnostic.json',dict(summary=summary,records=records,examples=examples,provenance=provenance(p,a)))
    print(a.path,a.source,summary['median_ms'],summary['p90_ms'],flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('command',choices=['semantic-smoke','benchmark'])
    ap.add_argument('--config',default='configs/m1_contract_fixes_smoke.json');ap.add_argument('--output',required=True)
    ap.add_argument('--device',default='cuda');ap.add_argument('--gpu-uuid');ap.add_argument('--path',choices=['identity','uniform','structure','semantic'],default='semantic')
    ap.add_argument('--source',choices=['precomputed','online'],default='online');a=ap.parse_args()
    p=json.loads(Path(a.config).read_text())
    if p['formal_semantic_mode'] is not None or p['semantic_smoke']['mode']!='synthetic_test':raise ValueError('This entry is test-only; no implicit formal semantic recipe')
    for f,digest in p['frozen_sources'].items():assert sha(f)==digest,f
    Path(a.output).mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(p['diagnostic']['torch_threads']);torch.manual_seed(p['seed']);np.random.seed(p['seed']);random.seed(p['seed'])
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True;torch.backends.cuda.matmul.allow_tf32=False
    if a.device.startswith('cuda'):
        if not a.gpu_uuid or os.environ.get('CUDA_VISIBLE_DEVICES')!=a.gpu_uuid:raise ValueError('Explicit GPU UUID and matching CUDA_VISIBLE_DEVICES required')
        guard(a.gpu_uuid)
        assert str(torch.cuda.get_device_properties(0).uuid).removeprefix('GPU-')==a.gpu_uuid.removeprefix('GPU-')
    if a.command=='semantic-smoke':semantic_train_smoke(p,a)
    else:benchmark(p,a)


if __name__=='__main__':main()

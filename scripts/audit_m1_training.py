"""Loss-role review: audit only, NEVER creates an optimizer or trains.

Exit 2 means the formal semantic recipe is still unselected. Offline fidelity
has no gradient requirement. No semantic labels/reliable masks are
fabricated from registration GT. Existing regularizers are dependency probes only.
"""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse,csv,hashlib,json,random,subprocess,time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from sglm.m1.semantic import DualBranchProvider,SemanticSpace,ImageBinding,image_content_hashes
from sglm.m1.pipeline import ModuleOneConfig,ModuleOneMatcher
from sglm.m1.compression import CompressionConfig
from sglm.m1.losses import configured_paired_js,batch_occupancy_regularizer,embedding_variance_regularizer
from sglm.m1.training_contract import GradientObservation,audit_gradient_roles,validate_contract
from sglm.t03.data import FullAffinePairs256
from sglm.identity_supervision import require_native_identity


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def tensor_hash(tensor):
    h=hashlib.sha256();h.update(str(tensor.dtype).encode());h.update(str(tuple(tensor.shape)).encode())
    h.update(tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def parameters_hash(model):
    return {name:tensor_hash(p) for name,p in model.named_parameters()}


def write(path,value):
    with Path(path).open('x') as f:json.dump(value,f,indent=2,allow_nan=False)


def quantiles(values):
    v=values.detach().float().cpu().flatten()
    if not len(v):return dict(count=0)
    if not bool(torch.isfinite(v).all()):raise AssertionError('Nonfinite diagnostic')
    return dict(count=len(v),minimum=float(v.min()),mean=float(v.mean()),median=float(v.median()),
        p10=float(torch.quantile(v,.1)),p90=float(torch.quantile(v,.9)),maximum=float(v.max()))


def gradient_probe(value,named_parameters):
    if not value.requires_grad:
        return dict(loss_value=float(value.detach()),requires_grad=False,has_path_to_semantic_parameters=False,
            gradients=None,reason='no autograd graph; allowed for an offline metric, not evidence of training failure')
    grads=torch.autograd.grad(value,[p for _,p in named_parameters],retain_graph=True,allow_unused=True)
    stats={}
    for (name,p),g in zip(named_parameters,grads):
        stats[name]=dict(connected=g is not None,norm=float(g.norm()) if g is not None else None,
            nonzero=int(g.count_nonzero()) if g is not None else 0,finite=bool(torch.isfinite(g).all()) if g is not None else None)
    nonzero=sum(g['norm'] is not None and g['norm']>0 for g in stats.values())
    return dict(loss_value=float(value.detach()),requires_grad=True,has_path_to_semantic_parameters=any(g['connected'] for g in stats.values()),
        nonzero_parameter_tensors=nonzero,gradients=stats)


def partition_diagnostics(result,semantic,b):
    rep=result.representation;ref=rep.original_feature_reference
    rep.validate(strict=True);r=rep.budget;n=ref.descriptors.shape[1]
    h,w=ref.coarse_coordinates.feature_hw;ch,cw=result.statistics['config']['cell_hw']
    valid=semantic.valid_mask[b];active_ids=torch.where(valid)[0]
    owner=torch.full((n,),-1,dtype=torch.long,device=rep.support_indices.device)
    lengths=[];cells=set();group_cells=[]
    for group in range(r):
        start,end=rep.support_offsets[b,group:group+2].tolist();ids=rep.support_indices[b,start:end]
        if not len(ids) or len(ids.unique())!=len(ids) or bool((owner[ids]>=0).any()):raise AssertionError('Invalid duplicate/empty CSR group')
        owner[ids]=group;lengths.append(len(ids));locations={(int(i)//w//ch,int(i)%w//cw) for i in ids.tolist()}
        if len(locations)!=1 or len(ids)>ch*cw:raise AssertionError('Cell crossing/member capacity failure')
        group_cells.append(list(next(iter(locations))));cells|=locations
        members=set(ids.tolist());seen={min(members)};pending=list(seen)
        while pending:
            i=pending.pop();y,x=divmod(i,w)
            for yy,xx in [(y-1,x),(y+1,x),(y,x-1),(y,x+1)]:
                j=yy*w+xx
                if 0<=yy<h and 0<=xx<w and j in members and j not in seen:seen.add(j);pending.append(j)
        if seen!=members:raise AssertionError('Disconnected group')
    if not torch.equal(owner>=0,valid):raise AssertionError('Missing/invalid member coverage')
    raw=ref.descriptors[b,active_ids].float();representatives=rep.representative_features[b].float()
    gathered=representatives[owner[active_ids]]
    cosine=F.cosine_similarity(raw,gathered,dim=-1)
    normalized=F.normalize(raw,dim=-1)
    pairwise=F.normalize(representatives,dim=-1)@F.normalize(representatives,dim=-1).T
    pairwise=pairwise[~torch.eye(r,dtype=torch.bool,device=pairwise.device)]
    probs=semantic.probabilities[b,active_ids]
    sums=torch.zeros(r,probs.shape[-1],device=probs.device).index_add(0,owner[active_ids],probs)
    mean=sums/torch.tensor(lengths,device=probs.device)[:,None]
    from sglm.m1.semantic import js_divergence
    return dict(representatives=r,raw_positions=n,valid_positions=len(active_ids),spatial_cell_count=len(cells),
        occupied_cells=sorted([list(c) for c in cells]),cell_hw=[ch,cw],member_limit=ch*cw,
        group_sizes=lengths,group_cells=group_cells,group_size_distribution=quantiles(torch.tensor(lengths)),
        coverage_ratio=float((owner>=0).sum()/valid.sum()),empty_groups=0,truncated_groups=0,invalid_groups=0,
        membership_covered_exactly_once=True,csr_length=int(rep.support_offsets[b,-1]),csr_capacity=rep.support_indices.shape[1],
        representative_ids=dict(first=0,last=r-1,implicit_contiguous_slots=True,duplicates=False,cross_sample=False),
        csr_indices_sha256=tensor_hash(rep.support_indices[b]),csr_offsets_sha256=tensor_hash(rep.support_offsets[b]),
        member_representative_cosine=quantiles(cosine),normalized_member_representative_l2=quantiles((normalized-gathered).norm(dim=-1)),
        representative_norms=quantiles(representatives.norm(dim=-1)),original_norms=quantiles(raw.norm(dim=-1)),
        representative_variance=float(representatives.var(0,unbiased=False).mean()),original_variance=float(raw.var(0,unbiased=False).mean()),
        inter_representative_cosine=quantiles(pairwise),all_representatives_identical=bool(torch.equal(representatives,representatives[:1].expand_as(representatives))),
        random_semantic_distribution_js=quantiles(js_divergence(probs,mean[owner[active_ids]])),
        semantic_diagnostic_scope='random untrained probabilities, not target-domain semantic fidelity')


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output',required=True)
    ap.add_argument('--config',default='configs/m1_loss_role_audit.json');ap.add_argument('--device',default='cpu')
    a=ap.parse_args();out=Path(a.output);out.mkdir(parents=True,exist_ok=False)
    cfg=json.loads(Path(a.config).read_text());baseline=cfg['base_revision']
    for file,digest in cfg['protected_source_sha256'].items():
        if sha(file)!=digest or Path(file).read_bytes()!=subprocess.check_output(['git','show',baseline+':'+file]):
            raise ValueError('Audit source/base contract differs: '+file)
    for file,digest in cfg['reviewed_source_sha256'].items():
        if sha(file)!=digest:raise ValueError('Reviewed contract source differs: '+file)
    selected_contract=json.loads(Path(cfg['semantic_contract']).read_text())
    contract_status=validate_contract(selected_contract)
    original=json.loads(Path(cfg['m1_config']).read_text());root=Path(original['source_root'])
    assert original['formal_semantic_mode'] is None and original['compression']['cell_hw']==[4,4]
    for name in ['checkpoint','training_plan']:assert sha(root/original[name])==original[name+'_sha256']
    torch.set_num_threads(4);torch.manual_seed(cfg['seed']);np.random.seed(cfg['seed']);random.seed(cfg['seed'])
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True;torch.backends.cuda.matmul.allow_tf32=False
    saved=torch.load(root/original['checkpoint'],map_location='cpu',weights_only=False)
    p=original['semantic_smoke'];space=SemanticSpace(p['mode'],p['k'],p['space_id'],p['version'],p['initialization'])
    provider=DualBranchProvider(space,**{k:p[k] for k in ['in_channels','hidden','embedding_dim','groups','temperature','prototype_dropout']})
    c=original['compression'];specs=[CompressionConfig('semantic',c[side+'_budget'],cell_hw=tuple(c['cell_hw']),lambda_sem=c['lambda_sem']) for side in ['optical','sar']]
    model=ModuleOneMatcher(saved['config'],ModuleOneConfig(True,*specs),provider).to(a.device).train()
    model.matcher.load_state_dict(saved['model'],strict=True)
    named=list(model.named_parameters());trainable=[(n,p) for n,p in named if p.requires_grad];frozen=[(n,p) for n,p in named if not p.requires_grad]
    assert sum(p.numel() for _,p in trainable)==10552 and sum(p.numel() for _,p in frozen)==37219
    before=parameters_hash(model);buffers_before={n:tensor_hash(t) for n,t in model.matcher.named_buffers()}
    ds=FullAffinePairs256(original['data_root'],root/original['training_plan'],'train',saved['config'])
    # read_images only: NO __getitem__, synthetic affine, paired GT, or val/test input.
    samples=[ds.samples[i] for i in cfg['train_indices']];images=[ds.read_images(i) for i in cfg['train_indices']]
    optical=torch.stack([torch.from_numpy(o.copy()).permute(2,0,1).float()/255 for o,s in images]).to(a.device)
    sar=torch.stack([torch.from_numpy(s.copy())[None].float()/255 for o,s in images]).to(a.device)
    valid=torch.ones(len(samples),256,256,dtype=torch.bool,device=a.device)
    bindings=tuple(ImageBinding(tuple(s['pair_id'] for s in samples),side,cfg['preprocessing_id'],image_content_hashes(image)) for side,image in [('optical',optical),('sar',sar)])
    start=time.perf_counter();output=model(optical,sar,valid,valid,image_bindings=bindings)
    if a.device.startswith('cuda'):torch.cuda.synchronize()
    elapsed=(time.perf_counter()-start)*1000
    optical_sem,sar_sem=output['semantic_outputs'];results=output['compression_results']
    assert optical_sem.image_binding==bindings[0] and sar_sem.image_binding==bindings[1]
    fidelity_values=[]
    for result in results:
        rep=result.representation;f=rep.original_feature_reference.descriptors
        for b in range(len(samples)):
            ids=rep.support_indices[b,:int(rep.support_offsets[b,-1])]
            owners=torch.repeat_interleave(torch.arange(rep.budget,device=f.device),result.group_sizes[b])
            fidelity_values.append((1-F.cosine_similarity(f[b,ids].float(),rep.representative_features[b,owners].float(),dim=-1)).mean())
    fidelity_metric=torch.stack(fidelity_values).mean()
    fidelity_probe=gradient_probe(fidelity_metric,trainable)
    # Disabled: do not construct same-coordinate placeholders or a reliability mask.
    pair=configured_paired_js(optical_sem,sar_sem,enabled=False)
    probes=dict(representative_fidelity=dict(purpose='diagnostic cosine, NOT a new optimized objective',**fidelity_probe),
        semantic_supervision=dict(status='not_computable',reason='no chosen mode/labels/mapped M1 teacher supervision'),
        paired_js=dict(effective_count=pair.count,reliability_ratio=0.,statistics=pair.statistics,**gradient_probe(pair.value,trainable)))
    for name,fn,sem in [('optional_batch_occupancy',batch_occupancy_regularizer,optical_sem),('optional_embedding_variance',embedding_variance_regularizer,sar_sem)]:
        loss=fn(sem);probes[name]=dict(purpose='existing component dependency check only; not selected for training',effective_count=loss.count,**gradient_probe(loss.value,trainable))
    role_audit=audit_gradient_roles(model,[
        GradientObservation('representative_fidelity','offline_metric',fidelity_metric),
        GradientObservation('semantic_supervision','disabled',None),
        GradientObservation('paired_js','disabled',None)])
    assert role_audit['audit_passed']
    # These calls must go through public protected routes. No direct local-head call.
    protected={}
    for name,fn in [('nonidentity_localize',lambda:model.localize(output,model.associate(output,0))),
                    ('nonidentity_identity_bridge_gate',lambda:require_native_identity(output)),
                    ('compressed_matching_loss',lambda:model.matching_loss(output))]:
        try:fn()
        except NotImplementedError as error:protected[name]=dict(rejected=True,message=str(error))
        else:raise AssertionError('Protected route unexpectedly accepted '+name)
    after=parameters_hash(model);buffers_after={n:tensor_hash(t) for n,t in model.matcher.named_buffers()}
    assert before==after and buffers_before==buffers_after
    assert not any(p.grad is not None for _,p in frozen)
    records=[]
    for b,sample in enumerate(samples):
        for side,result,sem,binding in zip(['optical','sar'],results,[optical_sem,sar_sem],bindings):
            record=dict(pair_id=sample['pair_id'],modality=side,sample_id=binding.sample_ids[b],input_sha256=binding.input_sha256[b],
                preprocessing_id=binding.preprocessing_id,source_file_sha256=sample[side+'_sha256'],
                semantic_available_ratio=float(sem.available_mask[b].float().mean()),
                semantic_supervision_effective_ratio=None,pair_supervision_ratio=0.,
                semantic_status='random_untrained_not_semantic_supervision',**partition_diagnostics(result,sem,b))
            records.append(record)
    assert all(r['spatial_cell_count']==64 and r['member_limit']==16 for r in records)
    shapes={k:list(output[k].shape) for k in ['optical_coarse','sar_coarse','optical_fine','sar_fine','optical_descriptors','sar_descriptors','coarse_correlation']}
    blockers=contract_status['missing']
    audit=dict(gate_passed=False,gradient_role_audit_passed=True,role_audit=role_audit,
        contract_status=contract_status,expected_stop=True,blockers=blockers,shapes=shapes,
        representative_shapes=[list(r.representation.representative_features.shape) for r in results],
        parameters=dict(trainable_count=sum(p.numel() for _,p in trainable),frozen_count=sum(p.numel() for _,p in frozen),
            trainable=[dict(name=n,shape=list(p.shape),numel=p.numel()) for n,p in trainable],
            frozen=[dict(name=n,shape=list(p.shape),numel=p.numel()) for n,p in frozen]),
        loss_dependency_probes=probes,protected_routes=protected,
        representative_requires_grad=[r.representation.representative_features.requires_grad for r in results],
        semantic_requires_grad=[s.probabilities.requires_grad for s in [optical_sem,sar_sem]],
        parameters_changed=[],max_parameter_update=0.,optimizer_created=False,optimization_steps=0,
        matching_buffers_unchanged=True,protected_gradients_present=False,all_parameter_hashes_unchanged=True,
        parameter_update_but_output_unchanged=dict(status='not_tested',reason='no parameter update in contract-only review'),
        implicit_cache_reuse=False,provider_type='shared learnable provider, modality-private heads; no precomputed cache',
        formal_semantic_mode=None,ground_truth_used_for_compression=False,training_or_val_comparison=False,
        performance=dict(single_audit_batch_wall_ms=elapsed,formal_timing=False,warmup=0,repeats=1,
            reason='one diagnostic batch; no latency/acceleration claim'),
        provenance=dict(base_revision=baseline,current_revision=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
            configuration=cfg,m1_configuration=original,checkpoint_sha256=original['checkpoint_sha256'],
            training_plan_sha256=original['training_plan_sha256'],torch=torch.__version__,numpy=np.__version__,device=a.device,
            source_sha256={str(p):sha(p) for p in sorted(Path('sglm/m1').glob('*.py'))}|{'scripts/audit_m1_training.py':sha('scripts/audit_m1_training.py')},
            seed=cfg['seed'],validation_used=False,test_used=False))
    write(out/'gradient_audit.json',audit);write(out/'per_sample.json',records)
    columns=['pair_id','modality','input_sha256','semantic_available_ratio','pair_supervision_ratio','representatives','spatial_cell_count','member_limit','empty_groups','truncated_groups','invalid_groups','coverage_ratio','csr_length','representative_variance','all_representatives_identical']
    with (out/'per_sample.csv').open('x',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=columns,extrasaction='ignore');writer.writeheader();writer.writerows(records)
    print(json.dumps(dict(gate_passed=False,gradient_role_audit_passed=True,blockers=blockers,representative_requires_grad=audit['representative_requires_grad'],
        semantic_requires_grad=audit['semantic_requires_grad'],parameters_changed=0,optimization_steps=0,shapes=shapes),indent=2),flush=True)
    raise SystemExit(2)


if __name__=='__main__':main()

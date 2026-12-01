"""Frozen B diagnosis. GT enters only explicit offline functions after fitting."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
from dataclasses import asdict
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import time
from types import SimpleNamespace
import numpy as np
import torch
import scripts.minimal_compress_recover as base
from sglm.b_loss_diagnosis import capture_stages, replay_local_selection, assert_replay_equal, owner_map, domain_set
from sglm.b_loss_offline import (nominal_grid, summarize_stages, localized_to_log, mechanisms,
                               run_auxiliary, trace_A1_usable)
from sglm.evaluation import fixed_synthetic_probes, evaluate_transform
from sglm.t02.data import AffinePairs256
from sglm.external_reference import cpu_input


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(path,value):
    with Path(path).open('x') as f:json.dump(base.clean(value),f,indent=2,allow_nan=False)
def save_log(path,value):
    with Path(path).open('xb') as file,gzip.GzipFile(fileobj=file,mode='wb',mtime=0,filename='') as f:
        f.write(json.dumps(base.clean(value),separators=(',',':'),allow_nan=False).encode())
def read_history(path):
    p=Path(path)
    with (p.open() if p.exists() else gzip.open(str(p)+'.gz','rt')) as f:return json.load(f)


def check_equal(pred,fit,history):
    serial=json.loads(json.dumps(base.serialize_prediction(pred)))
    for key in serial:assert serial[key]==history[key],key
    assert fit==history['estimation']


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('command',choices=['check24','full952'])
    ap.add_argument('--config',default='configs/b_loss_diagnosis_v1.json')
    ap.add_argument('--output',required=True);ap.add_argument('--device',default='cuda')
    args=ap.parse_args();out=Path(args.output);out.mkdir(parents=True,exist_ok=False)
    config=json.loads(Path(args.config).read_text())
    revision=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    for name,digest in config['frozen_source_sha256'].items():assert sha(name)==digest,('Frozen file changed',name)
    subprocess.run(['git','merge-base','--is-ancestor',config['frozen_base'],revision],check=True)
    a=SimpleNamespace(config=config['baseline_config'],device=args.device)
    p,cfg,state=base.setup(a)
    assert sha(config['parent_metadata'])==config['parent_metadata_sha256']
    with Path(config['parent_metadata']).open() as f:
        parent_metadata={r['pair_id']:r for r in (json.loads(line) for line in f) if r['pair_id'].startswith('osdataset/256/val/')}
    assert len(parent_metadata)==952 and all(r['parent_mapping']['status']=='verified' for r in parent_metadata.values())
    assert len({r['parent_mapping']['parent_pair_id'] for r in parent_metadata.values()})==238
    provenance=dict(running_revision=revision,frozen_base=config['frozen_base'],config=config,config_sha256=sha(args.config),
                    source_sha256={name:sha(name) for name in ['sglm/b_loss_diagnosis.py','sglm/b_loss_offline.py','scripts/diagnose_b_loss.py','configs/b_loss_diagnosis_v1.json','scripts/report_b_loss.py','scripts/render_b_loss.py','tests/test_b_loss_diagnosis.py','docs/B_LOSS_DIAGNOSIS_AUDIT_zh.md','docs/B_LOSS_DIAGNOSIS_zh.md']},
                    baseline_config=p,torch=torch.__version__,numpy=np.__version__,device=torch.cuda.get_device_name() if args.device.startswith('cuda') else 'cpu',
                    precision='BF16 autocast' if args.device.startswith('cuda') else 'FP32',production_timing=False,GT_used_only_after_production_fit=True,
                    parent_image_identifiers=config['parent_group_policy'],parent_metadata_sha256=config['parent_metadata_sha256'])
    write(out/'provenance.json',provenance)
    ds=AffinePairs256(p['data_root'],Path(p['source_root'])/p['validation_plan'],split='val',preload=False)
    assert len(ds)==952
    history={path:read_history(Path(config['history_root'])/'full952'/f'{path}_pairs.json') for path in ['A1','B']}
    order=[r['pair_id'] for r in history['B']['pairs']]
    assert order==[s['pair_id'] for s in ds.samples]==[r['pair_id'] for r in history['A1']['pairs']]
    models={path:base.build(path,p,cfg,state,args.device,'normal') for path in ['A1','B']}
    before_state={path:{k:v.clone() for k,v in model.state_dict().items()} for path,model in models.items()}
    indices=json.loads((Path(p['source_root'])/p['subsets']).read_text())['timing_indices'] if args.command=='check24' else list(range(952))
    (out/'pairs').mkdir();rows=[];started=time.monotonic()
    for iteration,index in enumerate(indices):
        item=ds[index];metadata=parent_metadata[item['pair_id']]
        assert metadata['optical']['sha256']==ds.samples[index]['optical_sha256'] and metadata['sar']['sha256']==ds.samples[index]['sar_sha256']
        data=cpu_input(item);predictions={};fits={};captures={};replays={};off_on=True
        # Production inference receives only images, masks, explicit bindings, no GT.
        with torch.inference_mode(),base.precision(args.device):
            for path in ['A1','B']:
                if args.command=='check24':
                    off_pred,off_fit=base.complete(models[path],data,cfg,args.device,trace=True)
                with capture_stages() as capture:
                    pred,fit=base.complete(models[path],data,cfg,args.device,trace=True)
                if args.command=='check24':
                    assert base.serialize_prediction(pred)==base.serialize_prediction(off_pred) and fit==off_fit
                    for key in pred['all_refinement_inputs_and_outputs']:
                        assert torch.equal(pred['all_refinement_inputs_and_outputs'][key],off_pred['all_refinement_inputs_and_outputs'][key]),key
                    del off_pred,off_fit
                check_equal(pred,fit,history[path]['pairs'][index])
                replay=replay_local_selection(capture['packs'],capture['associations'],capture['select_support_pairs'][0],models[path].recovery_config)
                assert_replay_equal(replay,capture['recover_members'])
                predictions[path]=pred;fits[path]=fit;captures[path]=capture;replays[path]=replay
        # First GT read by diagnosis, after both production predictions and fits.
        matrix=item['A_forward'].numpy()
        G,excluded,projections=nominal_grid(captures['B']['packs'],matrix)
        G1,excluded1,_=nominal_grid(captures['A1']['packs'],matrix)
        assert G==G1 and excluded==excluded1
        prior=history['B']['pairs'][index]['diagnostics']['support_recall']
        assert len(G)==prior['denominator']
        probes,truth=fixed_synthetic_probes(matrix,grid=cfg['evaluation']['probe_grid'],optical_mask=item['optical_valid_mask'],sar_aug_mask=item['sar_aug_valid_mask'])
        logs={};stage_sets_by_path={}
        with torch.inference_mode(),base.precision(args.device):
            for path in ['A1','B']:
                capture=captures[path];packs=capture['packs'];owners=[owner_map(q) for q in packs]
                log=localized_to_log(capture['localize_member_pairs'],matrix,G,fits[path])
                counts,sets=summarize_stages(G,owners,capture['associations'],capture['select_support_pairs'][0],replays[path],capture['localize_member_pairs'])
                old=history[path]['pairs'][index]['diagnostics']['support_recall']
                assert counts['H2']==old['support_hits'] and counts['H4']==old['recovered_member_hits_before_refinement_validity'] and counts['H5']==old['recovered_member_hits_after_refinement_validity']
                ev=evaluate_transform(fits[path]['matrix'],probes,truth,cfg['evaluation']['success_thresholds_px'],status=fits[path]['status'])
                assert ev==history[path]['pairs'][index]['evaluation']
                a0=capture['associations'];log.update(stage_counts=counts,estimation=fits[path],evaluation=ev,gt_assisted=False,
                    S1_domains=[dict(source=int(a0.source_ids[i]),target=int(a0.target_ids[i]),association=int(a0.association_ids[i]),probability=float(a0.scores[i])) for i in range(len(a0.source_ids))],
                    S2_domains=replays[path]['domains'],S3_records=replays[path]['S3'],S4_records=replays[path]['final'],
                    S3_S4_removed=replays[path]['removed'],recovery_counts=predictions[path]['counts'])
                if path=='B':log['member_comparison_edges']=replays[path]['all_edges']
                logs[path]=log;stage_sets_by_path[path]=sets
            details,mechanism_summary,domain_G=mechanisms(G,stage_sets_by_path['B'],captures['B']['packs'],captures['B'],replays['B'],matrix,projections,models['B'].recovery_config)
            aux={name:run_auxiliary(name,captures['B']['packs'],replays['B'],captures['B'],models['B'],cfg,matrix,G,probes,truth,domain_G) for name in config['gt_assisted']}
        owners=[owner_map(q) for q in captures['B']['packs']]
        usable={str(t):trace_A1_usable(logs['A1'],logs['B'],replays['B'],stage_sets_by_path['B'],owners,t) for t in [3,5]}
        record=dict(index=index,pair_id=item['pair_id'],parent_image_id=metadata['parent_mapping']['parent_pair_id'],parent_crop_xy=metadata['parent_mapping']['crop_xy'],A_forward=matrix.tolist(),transform_parameters=ds.samples[index]['parameters'],
                    image_bindings=[asdict(b) for b in predictions['B']['image_bindings']],
                    G=sorted(G),G_exclusions=excluded,projected_GT_centers=projections,
                    support_maps=[dict(members=pk.members[0].tolist(),valid=pk.member_valid[0].tolist(),sizes=pk.sizes[0].tolist(),original_valid=pk.original_valid[0].tolist()) for pk in captures['B']['packs']],
                    paths=logs,gt_assisted=aux,mechanism_members=details,mechanism_summary=mechanism_summary,A1_usable=usable,
                    audit=dict(production_history_exact=True,diagnostic_off_on_exact=off_on if args.command=='check24' else None,
                               stage_replay_exact=True,sets_nested=True,historical_counts_exact=True,GT_only_offline=True,aux_budgets_passed=True),
                    provenance_revision=revision)
        save_log(out/'pairs'/f'{index:04d}.json.gz',record)
        rows.append(dict(index=index,pair_id=item['pair_id'],G=len(G),H1=logs['B']['stage_counts']['H1'],H2=logs['B']['stage_counts']['H2'],H3=logs['B']['stage_counts']['H3'],H4=logs['B']['stage_counts']['H4']))
        if (iteration+1)%24==0 or index==indices[-1]:print(f'{iteration+1}/{len(indices)} pairs, elapsed {time.monotonic()-started:.1f}s',flush=True)
        del record,predictions,fits,captures,replays,aux,logs,capture,pred,log,packs,sets
    for path,model in models.items():
        assert all(not p.requires_grad and p.grad is None for p in model.parameters())
        assert all(torch.equal(value,model.state_dict()[key]) for key,value in before_state[path].items())
    write(out/'run_summary.json',dict(pairs=len(indices),indices=indices,rows=rows,all_audits_passed=True,all_parameters_buffers_unchanged=True,
                                     production_timing=False,diagnostic_wall_seconds=time.monotonic()-started,provenance=provenance))

if __name__=='__main__':main()

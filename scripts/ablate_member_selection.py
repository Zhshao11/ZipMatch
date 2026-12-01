"""Five fixed-S2 member selection ablations. GT only for Oracle/offline metrics."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse,gzip,hashlib,json,subprocess,time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
import scripts.minimal_compress_recover as base
from sglm.member_selection_ablation import hungarian_records,coarse_geometry_filter
from sglm.b_loss_diagnosis import capture_stages,replay_local_selection,assert_replay_equal,to_recovered,pair_set
from sglm.b_loss_offline import nominal_grid,localized_to_log
from sglm.m1.recovery import localize_member_pairs
from sglm.evaluation import estimate_from_correspondences,fixed_synthetic_probes,evaluate_transform,summarize_evaluations
from sglm.external_reference import cpu_input
from sglm.t02.data import AffinePairs256


def write(path,value):
    with Path(path).open('x') as f:json.dump(base.clean(value),f,indent=2,allow_nan=False)
def save(path,value):
    with Path(path).open('xb') as f,gzip.GzipFile(fileobj=f,mode='wb',filename='',mtime=0) as z:z.write(json.dumps(base.clean(value),separators=(',',':'),allow_nan=False).encode())
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('command',choices=['check24','full952']);ap.add_argument('--config',default='configs/member_selection_ablation_v1.json');ap.add_argument('--output',required=True);ap.add_argument('--device',default='cuda')
    a=ap.parse_args();out=Path(a.output);out.mkdir(parents=True,exist_ok=False);(out/'pairs').mkdir()
    spec=json.loads(Path(a.config).read_text());revision=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    subprocess.run(['git','merge-base','--is-ancestor',spec['frozen_base'],revision],check=True)
    for path,digest in spec['frozen_source_sha256'].items():assert sha(path)==digest,path
    p,cfg,state=base.setup(SimpleNamespace(config=spec['baseline_config'],device=a.device))
    model=base.build('B',p,cfg,state,a.device,'normal');before={k:v.clone() for k,v in model.state_dict().items()}
    source_paths=['scripts/ablate_member_selection.py','sglm/member_selection_ablation.py','tests/test_member_selection_ablation.py','configs/member_selection_ablation_v1.json']
    provenance=dict(running_revision=revision,frozen_base=spec['frozen_base'],config=spec,config_sha256=sha(a.config),baseline_config=p,source_sha256={x:sha(x) for x in source_paths},torch=torch.__version__,numpy=np.__version__,precision='BF16 autocast',device=torch.cuda.get_device_name() if a.device.startswith('cuda') else 'CPU',production_timing=False)
    write(out/'provenance.json',provenance)
    ds=AffinePairs256(p['data_root'],Path(p['source_root'])/p['validation_plan'],split='val',preload=False);assert len(ds)==952
    indices=json.loads((Path(p['source_root'])/p['subsets']).read_text())['timing_indices'] if a.command=='check24' else list(range(952))
    all_evals={path:[] for path in spec['paths']};counts={path:[] for path in spec['paths']};begin=time.monotonic()
    for it,index in enumerate(indices):
        item=ds[index];data=cpu_input(item)
        with gzip.open(Path(spec['history_root'])/'full952/pairs'/f'{index:04d}.json.gz','rt') as f:history=json.load(f)
        assert history['pair_id']==item['pair_id']
        # GT-free decisions first, before matrix/G/probe access in this runner.
        with torch.inference_mode(),base.precision(a.device):
            with capture_stages() as capture:pred,fit=base.complete(model,data,cfg,a.device,trace=True)
            replay=replay_local_selection(capture['packs'],capture['associations'],capture['select_support_pairs'][0],model.recovery_config);assert_replay_equal(replay,capture['recover_members'])
            normal=history['paths']['B']
            assert replay['final']==normal['S4_records'] and replay['all_edges']==normal['member_comparison_edges'] and fit==normal['estimation']
            original=capture['localize_member_pairs']
            for k,old_key in [('source','source'),('target','target'),('coarse_target','coarse_target')]:assert original[k].float().tolist()==[r[old_key] for r in normal['points']]
            assignments={'mutual':replay['final'],'hungarian':hungarian_records(replay['all_edges'])}
            filters={}
            for name in ['mutual','hungarian']:
                assignments[name+'_geometry'],filters[name+'_geometry']=coarse_geometry_filter(assignments[name],cfg['evaluation'],cfg['seed'])
            # Same-count Hungarian secondary diagnostic separates score objective from count.
            cap=len(replay['final']);assignments['hungarian_same_count']=hungarian_records(replay['all_edges'],cap,cap)
            localized={'mutual':original};fits={'mutual':fit}
            for name in ['hungarian','mutual_geometry','hungarian_geometry','hungarian_same_count']:
                records=assignments[name]
                assert pair_set(records)<=pair_set(replay['all_edges']) and len(records)<=1024
                assert len({r['source'] for r in records})==len(records)==len({r['target'] for r in records})
                recovered=to_recovered(records,replay['domains'],pred['source'].device)
                local=localize_member_pairs(model.matcher.local,*capture['packs'],recovered);v=local['valid']
                xyz=[local[k][v].float().cpu().numpy() for k in ['source','target','member_scores']]
                fits[name]=estimate_from_correspondences(*xyz,cfg['evaluation'],seed=cfg['seed'],include_inlier_indices=True);localized[name]=local
        # Explicit offline truth access only after four nonoracle paths finished.
        matrix=item['A_forward'].numpy();G,excluded,_=nominal_grid(capture['packs'],matrix);assert G==set(map(tuple,history['G']))
        probes,truth=fixed_synthetic_probes(matrix,grid=cfg['evaluation']['probe_grid'],optical_mask=item['optical_valid_mask'],sar_aug_mask=item['sar_aug_valid_mask'])
        logs={}
        for name,local in localized.items():
            log=localized_to_log(local,matrix,G,fits[name]);ev=evaluate_transform(fits[name]['matrix'],probes,truth,cfg['evaluation']['success_thresholds_px'],status=fits[name]['status'])
            log.update(name=name,gt_assisted=False,selected_records=assignments[name],estimation=fits[name],evaluation=ev,geometry_filter=filters.get(name),nominal_retained=len(G&pair_set(assignments[name])))
            if name=='mutual':assert ev==normal['evaluation']
            logs[name]=log
        # Reuse exactly the audited prior Oracle, same frozen S2/weights/point cap.
        oracle=history['gt_assisted']['B_diag_member_selection'];assert oracle['candidates']==replay['domains']
        assert len(oracle['selected_records'])<=len(replay['final'])
        logs['oracle']=dict(oracle,name='oracle',gt_assisted=True,source='audited prior B_diag_member_selection',source_revision=history['provenance_revision'])
        record=dict(index=index,pair_id=item['pair_id'],parent_image_id=history['parent_image_id'],paths=logs,secondary_paths=['hungarian_same_count'],
                    fixed_S2=replay['domains'],member_comparisons=len(replay['all_edges']),original_member_count=len(replay['final']),
                    all_assignments_within_original_edges=True,production_history_exact=True,GT_only_oracle_and_metrics=True,provenance_revision=revision)
        save(out/'pairs'/f'{index:04d}.json.gz',record)
        for name in spec['paths']:all_evals[name].append(logs[name]['evaluation']);counts[name].append(logs[name]['geometry']['input_points'])
        if (it+1)%100==0 or it+1==len(indices):print(f'{it+1}/{len(indices)} pairs; {time.monotonic()-begin:.1f}s',flush=True)
        del record,logs,history,capture,replay,localized,pred
    assert all(torch.equal(v,model.state_dict()[k]) for k,v in before.items())
    summaries={name:dict(**summarize_evaluations(es),mean_points=float(np.mean(counts[name]))) for name,es in all_evals.items()}
    write(out/'run_summary.json',dict(pairs=len(indices),indices=indices,summaries=summaries,parameters_and_buffers_unchanged=True,history_regression_exact=True,wall_seconds=time.monotonic()-begin,formal_timing=False,provenance=provenance))
    print(json.dumps(summaries,indent=2),flush=True)

if __name__=='__main__':main()

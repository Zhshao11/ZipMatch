"""Fixed-quota E0-E3 ranking controls and pre-refinement member-quality audit."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse,gzip,hashlib,json,subprocess,time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
import scripts.minimal_compress_recover as base
from sglm.oracle_ranking_controls import gt_rank_without_uniqueness,descriptor_rank_greedy,member_quality
from sglm.b_loss_diagnosis import capture_stages,replay_local_selection,assert_replay_equal,to_recovered,pair_set,owner_map
from sglm.b_loss_offline import greedy_member_diagnosis,nominal_grid,localized_to_log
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
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('command',choices=['check24','full952']);ap.add_argument('--config',default='configs/oracle_ranking_controls_v1.json');ap.add_argument('--output',required=True);ap.add_argument('--device',default='cuda')
    a=ap.parse_args();out=Path(a.output);out.mkdir(parents=True,exist_ok=False);(out/'pairs').mkdir()
    spec=json.loads(Path(a.config).read_text());revision=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    subprocess.run(['git','merge-base','--is-ancestor',spec['frozen_base'],revision],check=True)
    for path,digest in spec['frozen_source_sha256'].items():assert sha(path)==digest,path
    p,cfg,state=base.setup(SimpleNamespace(config=spec['baseline_config'],device=a.device))
    model=base.build('B',p,cfg,state,a.device,'normal');before={k:v.clone() for k,v in model.state_dict().items()}
    source_paths=['scripts/ablate_oracle_ranking.py','sglm/oracle_ranking_controls.py','tests/test_oracle_ranking_controls.py','configs/oracle_ranking_controls_v1.json']
    provenance=dict(running_revision=revision,frozen_base=spec['frozen_base'],config=spec,config_sha256=sha(a.config),baseline_config=p,source_sha256={x:sha(x) for x in source_paths},torch=torch.__version__,numpy=np.__version__,precision='BF16 autocast',device=torch.cuda.get_device_name() if a.device.startswith('cuda') else 'CPU',production_timing=False)
    write(out/'provenance.json',provenance)
    ds=AffinePairs256(p['data_root'],Path(p['source_root'])/p['validation_plan'],split='val',preload=False);assert len(ds)==952
    indices=json.loads((Path(p['source_root'])/p['subsets']).read_text())['timing_indices'] if a.command=='check24' else list(range(952))
    all_evals={name:[] for name in spec['paths']};all_counts={name:[] for name in spec['paths']};begin=time.monotonic()
    for it,index in enumerate(indices):
        item=ds[index];data=cpu_input(item)
        history_file=Path(spec['history_root'])/'full952/pairs'/f'{index:04d}.json.gz'
        with gzip.open(history_file,'rt') as f:history=json.load(f)
        assert history['pair_id']==item['pair_id']
        # Production and descriptor-only E3 decisions first, no GT is supplied.
        with torch.inference_mode(),base.precision(a.device):
            with capture_stages() as capture:pred,fit=base.complete(model,data,cfg,a.device,trace=True)
            replay=replay_local_selection(capture['packs'],capture['associations'],capture['select_support_pairs'][0],model.recovery_config);assert_replay_equal(replay,capture['recover_members'])
            assert replay['all_edges']==history['paths']['B']['member_comparison_edges'] and replay['final']==history['paths']['B']['S4_records']
            assert fit==history['paths']['B']['estimation']
            original=capture['localize_member_pairs']
            for key in ['source','target','coarse_target']:assert original[key].float().tolist()==[r[key] for r in history['paths']['B']['points']]
            quota=len(replay['final']);selected={'E0':replay['final'],'E3':descriptor_rank_greedy(replay['all_edges'],quota)}
        # Explicit GT-assisted diagnostic choices, only here.
        matrix=item['A_forward'].numpy();G,excluded,_=nominal_grid(capture['packs'],matrix)
        assert G==set(map(tuple,history['G']))
        selected['E1']=gt_rank_without_uniqueness(replay['all_edges'],matrix,quota)
        selected['E2']=greedy_member_diagnosis(replay['all_edges'],matrix,quota)
        old_oracle=history['gt_assisted']['B_diag_member_selection']
        assert selected['E2']==old_oracle['selected_records']
        # Fairness is an exact count constraint, never silently use fewer points.
        if any(len(rows)!=quota for rows in selected.values()):raise RuntimeError(f'Exact common quota deficit at {index}: '+str({name:len(rows) for name,rows in selected.items()}))
        owners=[owner_map(q) for q in capture['packs']];domains={(d['source'],d['target']) for d in replay['domains']}
        covered_G={(u,v) for u,v in G if (int(owners[0][u]),int(owners[1][v])) in domains}
        assert len(covered_G)==history['paths']['B']['stage_counts']['H2']
        probes,truth=fixed_synthetic_probes(matrix,grid=cfg['evaluation']['probe_grid'],optical_mask=item['optical_valid_mask'],sar_aug_mask=item['sar_aug_valid_mask'])
        logs={}
        with torch.inference_mode(),base.precision(a.device):
            for name in spec['paths']:
                rows=selected[name]
                assert pair_set(rows)<=pair_set(replay['all_edges']) and len(pair_set(rows))==quota
                if name!='E1':assert len({r['source'] for r in rows})==len({r['target'] for r in rows})==quota
                if name=='E0':local=original;fitted=fit
                else:
                    local=localize_member_pairs(model.matcher.local,*capture['packs'],to_recovered(rows,replay['domains'],pred['source'].device));v=local['valid']
                    xyz=[local[k][v].float().cpu().numpy() for k in ['source','target','member_scores']]
                    fitted=estimate_from_correspondences(*xyz,cfg['evaluation'],seed=cfg['seed'],include_inlier_indices=True)
                ev=evaluate_transform(fitted['matrix'],probes,truth,cfg['evaluation']['success_thresholds_px'],status=fitted['status'])
                log=localized_to_log(local,matrix,G,fitted)
                log.update(name=name,gt_assisted=name in ['E1','E2'],selected_records=rows,estimation=fitted,evaluation=ev,
                           member_quality=member_quality(rows,G,matrix,covered_G),quota=quota,source_and_target_reuse_allowed=name=='E1')
                if name=='E0':assert ev==history['paths']['B']['evaluation']
                if name=='E2':
                    assert fitted==old_oracle['estimation'] and ev==old_oracle['evaluation'] and log['points']==old_oracle['points']
                logs[name]=log;all_evals[name].append(ev);all_counts[name].append(log['geometry']['input_points'])
        record=dict(index=index,pair_id=item['pair_id'],parent_image_id=history['parent_image_id'],A_forward=matrix.tolist(),G=sorted(G),covered_G=sorted(covered_G),
                    fixed_S2=replay['domains'],member_comparisons=len(replay['all_edges']),common_quota=quota,paths=logs,
                    history_sha256=sha(history_file),provenance_revision=revision,
                    audit=dict(production_B_history_exact=True,E2_prior_oracle_exact=True,all_exact_common_quota=True,S2_fixed=True,no_duplicate_edges=True,GT_only_E1_E2_and_offline_metrics=True))
        save(out/'pairs'/f'{index:04d}.json.gz',record)
        if (it+1)%100==0 or it+1==len(indices):print(f'{it+1}/{len(indices)} pairs; {time.monotonic()-begin:.1f}s',flush=True)
        del logs,record,history,capture,pred,replay,selected
    assert all(torch.equal(value,model.state_dict()[key]) for key,value in before.items())
    summaries={name:dict(**summarize_evaluations(ev),mean_points=float(np.mean(all_counts[name]))) for name,ev in all_evals.items()}
    write(out/'run_summary.json',dict(pairs=len(indices),indices=indices,summaries=summaries,all_parameters_buffers_unchanged=True,all_exact_quotas=True,all_baseline_oracle_regressions_exact=True,wall_seconds=time.monotonic()-begin,production_timing=False,provenance=provenance))
    print(json.dumps(summaries,indent=2),flush=True)

if __name__=='__main__':main()

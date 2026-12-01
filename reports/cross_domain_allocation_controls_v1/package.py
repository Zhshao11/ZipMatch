"""Verify local source mirror and every saved result before versioned delivery."""
from collections import Counter
from pathlib import Path
import gzip,hashlib,json

ROOT=Path(__file__).resolve().parent
SOURCE=ROOT.parent.parent/'implementation'
def read(name):return json.loads((ROOT/name).read_text())
def require(c,msg):
    if not c:raise ValueError(msg)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(name,v):(ROOT/name).write_text(json.dumps(v,indent=2,ensure_ascii=False)+'\n')

run=read('full952/run_summary.json');gate=read('check24/run_summary.json');audit=read('summary/audit.json');p=run['provenance'];solver=read('summary/solver_summary.json')
require(run['pairs']==952 and run['indices']==list(range(952)),'Wrong952 list/order')
require(gate['pairs']==24 and gate['all_explicit_audits_passed'],'Missing24 gate')
require(run['all_explicit_audits_passed'] and run['all_parameters_buffers_unchanged'],'Frozen run audit failed')
require(audit['pairs']==952 and audit['all_explicit_audits_passed'] and all(x['all_passed'] for x in audit['checks']),'Independent replay incomplete')
require(read('config.json')==p['config'],'Delivery config differs')
require(sha(ROOT/'summarize.py')==audit['source_sha256'],'Summary source differs after replay')
require('362 passed, 1 skipped' in (ROOT/'tests.txt').read_text(),'Unexpected test report')
for name,digest in {**p['config']['frozen_source_sha256'],**p['source_sha256']}.items():require(sha(SOURCE/name)==digest,'Source differs: '+name)
files=sorted((ROOT/'full952/pairs').glob('*.gz'));require(len(files)==952,'Incomplete pair artifacts')
states=Counter();raw_order=coverage_ok=0;exceptions=[];GTms=[]
for index,file in enumerate(files):
    with gzip.open(file,'rt') as f:r=json.load(f)
    require(r['index']==index and r['running_revision']==p['running_revision'],'Pair code/order differs')
    a=r['allocation']['method_audit'];h=r['allocation']['H_solver'];states[h['status']]+=1
    require(all(len(log['points'])==r['K'] for log in r['paths'].values()),'Downstream K differs')
    require(a['G0']['raw_numerator']>=a['H']['raw_numerator']>=a['D0']['raw_numerator'],'Raw objective order failed');raw_order+=1
    require(a['H']['source_occupied']>=a['D0']['source_occupied'] and a['H']['target_occupied']>=a['D0']['target_occupied'],'H coverage failed');coverage_ok+=1
    if h['exception']:
        require(not h['primary_proven_optimal'] and h['returned_D0'],'Exception mislabeled optimal')
        require(r['paths']['H']['selected_records']==r['paths']['D0']['selected_records'],'Exception not known D0 feasible')
        exceptions.append(dict(index=index,pair_id=r['pair_id'],status=h['status'],exception=h['exception'],upper=h['upper_bound_integer'],best=h['best_feasible_objective_integer'],gap=h['relative_gap']))
    GTms.append(r['offline_GT_audit_ms'])
require(dict(states)==solver['statuses'],'Solver summary differs')
write('version.json',dict(
    reference_delivery=p['reference_delivery'],previous_actual_running_revision=p['previous_running_revision'],
    previous_final_delivery_revision=p['previous_delivery_revision'],previous_difference=p['previous_difference'],
    actual_running_revision=p['running_revision'],branch='codex/cross-domain-allocation-controls-v1',
    final_delivery_commit_resolution='git log -1 --format=%H -- reports/cross_domain_allocation_controls_v1/report.md',
    delivery_difference_from_running_revision='Only reports/cross_domain_allocation_controls_v1 artifacts; computing sources unchanged, verified before commit',
    source_sha256=p['source_sha256'],frozen_source_sha256=p['config']['frozen_source_sha256'],config_sha256=p['config_sha256'],
    summary_source_sha256=audit['source_sha256'],summary_analysis_revision=audit['analysis_revision'],
    checkpoint_sha256=p['baseline_config']['checkpoint_sha256'],validation_plan_sha256=p['baseline_config']['validation_plan_sha256'],subsets_sha256=p['baseline_config']['subsets_sha256'],
    torch=p['torch'],scipy=p['scipy'],highs=p['highs'],device=p['device'],precision=p['precision'],batch=p['batch'],seed=p['config']['seed'],
    source_root=p['baseline_config']['source_root'],checkpoint=p['baseline_config']['checkpoint'],validation_plan=p['baseline_config']['validation_plan'],subsets=p['baseline_config']['subsets']))
write('delivery_audit.json',dict(
    implemented=True,unit_tested=True,check24_completed=True,full952_completed=True,cost24_standalone_calls=120,independent_replay_completed=True,
    tests=dict(passed=362,skipped=1,new_tests=15),exact_feasibility_and_original_score_tolerance=0,
    default_B_unchanged=True,all_shared_edge_localization_exact=True,all_final_RANSAC_replays_exact=True,
    all_pair_K_unchanged=True,all_original_edges_scores_frozen=True,all_new_outputs_use_canonical_Mdk=True,
    raw_G0_ge_H_ge_D0_passed_pairs=raw_order,H_bilateral_coverage_passed_pairs=coverage_ok,
    H_solver_states=dict(states),H_exceptions=exceptions,H_proven_optimal_pairs=solver['primary_certified'],H_exact_feasible_pairs=952,
    historical_D0_vs_D_changed_pairs=audit['history_D_changed'],historical_G0_vs_G_changed_pairs=audit['history_G_changed'],
    offline_GT_audit_total_seconds=sum(GTms)/1000,selection_uses_GT=False,default_production_changed=False,
    source_hashes_match_actual_running_revision=True,
    independent_replay_wall_seconds=audit['wall_seconds'],full952_wall_seconds=run['wall_seconds'],
    unverified=['Independent unused generalization evaluation','Upper-level scene clustering',
                'Root cause of three native HiGHS worker aborts','Independent exact rational MIP optimality proof',
                'Production-ready H solver robustness','Production/deployment latency benefits',
                'C+H or any new scoring/coverage/training method (intentionally not implemented)']))
entries={str(f.relative_to(ROOT)):dict(bytes=f.stat().st_size,sha256=sha(f)) for f in sorted(ROOT.rglob('*'))
         if f.is_file() and f.name!='manifest.json' and '__pycache__' not in f.parts}
write('manifest.json',dict(algorithm='sha256',files=entries,exclusions=['manifest.json itself','__pycache__']))
print('Verified',len(entries),'artifacts;',sum(v['bytes'] for v in entries.values()),'bytes')

"""Verify saved ten-method deliverable, exact source identity and artifacts."""
from pathlib import Path
import gzip,hashlib,json
from collections import Counter

R=Path(__file__).resolve().parent;S=R.parent.parent
def j(n):return json.loads((R/n).read_text())
def require(c,msg):
    if not c:raise ValueError(msg)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(n,v):(R/n).write_text(json.dumps(v,indent=2,ensure_ascii=False)+'\n')
run=j('full952/run_summary.json');gate=j('check24/run_summary.json');audit=j('summary/audit.json');p=run['provenance']
require(run['pairs']==952 and run['indices']==list(range(952)),'Wrong952 count/order')
require(gate['pairs']==24 and gate['all_explicit_audits_passed'],'Missing gate24')
require(run['all_explicit_audits_passed'] and run['all_parameters_buffers_unchanged'],'Main run failed')
require(audit['pairs']==952 and audit['all_explicit_audits_passed'] and all(x['all_passed'] for x in audit['checks']),'Replay incomplete')
require(j('config.json')==p['config'],'Config differs')
require(sha(R/'summarize.py')==audit['source_sha256'],'Summary source changed after replay')
for n,digest in {**p['source_sha256'],**p['config']['frozen_source_sha256']}.items():require(sha(S/n)==digest,'Execution source changed: '+n)
require('376 passed, 1 skipped' in (R/'tests_execution.txt').read_text(),'Wrong execution tests')
require('379 passed, 1 skipped' in (R/'tests_final.txt').read_text(),'Wrong final tests')
names=['B','D0','G0','C','Q','E1','E2','E3','A_anchor','A_anchor_explorer'];files=sorted((R/'full952/pairs').glob('*.gz'));require(len(files)==952,'Missing pair logs')
Aphase=Counter();reason=Counter();GT_seconds=0.;shared=0;anchor_equal_B=0
for index,f in enumerate(files):
    with gzip.open(f,'rt') as z:r=json.load(z)
    require(r['index']==index and r['running_revision']==p['running_revision'],'Pair source/order differs')
    require(set(r['paths'])==set(names),'Missing method')
    require(all(len(v['points'])==r['K'] for v in r['paths'].values()),'K changed')
    for n,a in r['allocation']['A'].items():
        require(a['actual_anchor']+a['actual_explorer']==r['K'],'A phase count differs')
        require(len(a['trace'])+len(a['excluded'])==r['edge_count'],'A reason partition incomplete')
        require(len({x['edge_index'] for x in a['trace']}|{x['edge_index'] for x in a['excluded']})==r['edge_count'],'A candidate IDs not partition')
        Aphase[n+':Anchor']+=a['actual_anchor'];Aphase[n+':Explorer']+=a['actual_explorer'];reason.update(a['excluded_reason_counts'])
    GT_seconds+=r['offline_GT_audit_ms']/1000;shared+=r['shared_localization_exact_comparisons'];anchor_equal_B+=r['paths']['A_anchor']['selected_records']==r['paths']['B']['selected_records']
optional=['sglm/allocation_q_full.py','scripts/diagnose_q_full.py','tests/test_allocation_q_full.py']
write('version.json',dict(reference_delivery=p['reference_delivery'],previous_actual_running_revision=p['previous_running_revision'],previous_final_delivery_revision=p['previous_delivery_revision'],previous_difference=p['previous_difference'],
    actual_main_running_revision=p['running_revision'],branch='codex/cross-domain-allocation-strategies-v1',source_sha256=p['source_sha256'],frozen_source_sha256=p['config']['frozen_source_sha256'],config_sha256=p['config_sha256'],
    final_delivery_commit_resolution='git log -1 --format=%H -- reports/cross-domain-allocation-strategies-v1/report.md',
    delivery_difference='Main ten-method execution sources unchanged; final delivery adds optional Q_full module/CLI/tests, updated design docs and result artifacts. Q_full does not participate in full952/cost24.',
    optional_Q_full_source_sha256={n:sha(S/n) for n in optional},optional_Q_full_status='3 unit tests only; not included in main table or952/cost24',
    summary_source_sha256=audit['source_sha256'],summary_analysis_revision=audit['analysis_revision'],checkpoint_sha256=p['baseline_config']['checkpoint_sha256'],validation_plan_sha256=p['baseline_config']['validation_plan_sha256'],subsets_sha256=p['baseline_config']['subsets_sha256'],
    torch=p['torch'],device=p['device'],precision=p['precision'],derived_objective_precision=p['derived_objective_precision'],tau=p['tau'],batch=1,seed=p['config']['seed']))
write('delivery_audit.json',dict(implemented=True,unit_tested=True,check24_completed=True,full952_completed=True,cost24_standalone_calls=240,independent_replay_completed=True,
    execution_tests=dict(passed=376,skipped=1,new=14),final_tests=dict(passed=379,skipped=1,new=17,optional_Q_full=3),
    exact_original_scores_tolerance=0,exact_selected_sets_tolerance=0,all_K_equal=True,all_one_to_one=True,all_edges_original=True,
    fixed_Mdk_all_D0_G0_C_Q_E=True,default_B_unchanged=True,references_B_D0_G0_C_exact=True,
    shared_localization_exact_comparisons=shared,A_anchor_equal_B_selected_pairs=anchor_equal_B,A_candidate_reason_partitions_complete=True,A_phase_totals=dict(Aphase),A_excluded_reasons=dict(reason),
    solver_exceptions=audit['solver_exceptions'],timeouts=audit['timeouts'],selection_infeasible=audit['selection_infeasible'],A_fallbacks=audit['A_fallbacks'],A_capacity_avoidances=audit['A_capacity_avoidances'],
    GT_used_in_selection=False,GT_audit_total_seconds=GT_seconds,source_hashes_match_execution=True,
    main_run_wall_seconds=run['wall_seconds'],independent_replay_wall_seconds=audit['wall_seconds'],
    intentionally_not_run=['Q_full full952/backend benchmark','Geo experiment','Training or C/Q/E/A combinations','Parameter/temperature/ratio search'],
    unverified=['Independent generalization evaluation','Upper-level original-scene dependence','Novelty or paper reproduction claims','A global optimality (greedy only)','Production deployment latency benefit']))
entries={str(f.relative_to(R)):dict(bytes=f.stat().st_size,sha256=sha(f)) for f in sorted(R.rglob('*')) if f.is_file() and f.name!='manifest.json' and '__pycache__' not in f.parts}
write('manifest.json',dict(algorithm='sha256',files=entries,exclusions=['manifest.json itself','__pycache__']))
print('Verified',len(entries),'artifacts;',sum(x['bytes'] for x in entries.values()),'bytes')

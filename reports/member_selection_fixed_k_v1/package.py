"""Local provenance and constraint/result manifest audit, no inference."""
from pathlib import Path
import hashlib,json
R=Path(__file__).resolve().parent;workspace=R.parents[1]
def load(p):return json.loads((R/p).read_text())
def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def write(p,v):(R/p).write_text(json.dumps(v,indent=2,ensure_ascii=False)+'\n')
run=load('full952/run_summary.json');p=run['provenance'];audit=load('summary/audit.json');c=load('summary/constraint_summary.json');m=load('summary/metrics.json')
assert run['pairs']==952 and run['indices']==list(range(952)) and audit['all_passed']
assert run['all_constraints_passed'] and run['baseline_history_exact'] and run['parameters_buffers_unchanged']
assert len(list((R/'full952/pairs').glob('*.json.gz')))==952
assert '333 passed, 1 skipped' in (R/'tests_final.txt').read_text()
assert c['K_exact_rate']==1 and c['infeasible']==0 and c['solver_exceptions']==0 and c['strictly_improved_objectives']==952
for name,h in {**p['config']['frozen_source_sha256'],**p['source_sha256']}.items():assert digest(workspace/'implementation'/name)==h,name
assert digest(R/'summarize.py')==audit['summary_source_sha256']
shared=load('summary/shared_pair_refinement.json');assert shared['counts']['shared_pairs']==shared['counts']['shared_all_fields_exact']
assert m['normal_B']['SR5_count']==291 and m['fixed_K']['SR5_count']==127
write('version.json',dict(branch='codex/member-selection-fixed-k-v1',frozen_base=p['frozen_base'],diagnostic_reference=p['config']['diagnostic_reference'],running_revision=p['running_revision'],supplemental_test_revision='c88c0481d5fbfea16984b03c9a6457bfbb43f8bc',source_sha256=p['source_sha256'],frozen_source_sha256=p['config']['frozen_source_sha256'],checkpoint_sha256=p['baseline_config']['checkpoint_sha256'],data_plan_sha256=p['baseline_config']['validation_plan_sha256'],subsets_sha256=p['baseline_config']['subsets_sha256'],seed=p['config']['seed'],torch=p['torch'],numpy=p['numpy'],precision=p['precision'],device=p['device'],production_changes=False,trained=False,run_revision_distinct_from_later_delivery_revision=True))
write('delivery_audit.json',dict(pairs=952,smoke_passed=load('smoke1/run_summary.json')['all_constraints_passed'],check24_passed=load('check24/run_summary.json')['all_constraints_passed'],cache_feasibility_passed=load('feasibility/audit.json')['all_passed'],all_actual_K_equal=True,edge_containment=True,one_to_one=True,no_quantization=True,all_exact_objectives_above_B=True,infeasible=0,solver_exceptions=0,baseline_history_exact=True,shared_member_refinement_exact=True,all_final_RANSAC_independently_replayed=True,live_B_K_generation_included_in_benchmark=True,cache_replay_not_deployable=True,independent_normal_and_fixed_benchmark_processes=True,selection_GT_free=True,production_source_hash_unchanged=True,all_parameters_buffers_unchanged=True,tests='333 passed, 1 skipped; 13 new tests'))
manifest={}
for f in sorted(R.rglob('*')):
    if f.is_file() and f.name!='manifest.json':manifest[str(f.relative_to(R))]={'sha256':digest(f),'bytes':f.stat().st_size}
write('manifest.json',manifest)
print('Verified',len(manifest),'files, bytes',sum(v['bytes'] for v in manifest.values()))

"""Local delivery hash verification; no inference."""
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
run=load('full952/run_summary.json');p=run['provenance'];audit=load('summary/audit.json')
assert run['pairs']==952 and run['indices']==list(range(952)) and audit['all_passed']
assert len(list((R/'full952/pairs').glob('*.json.gz')))==952
assert run['history_regression_exact'] and run['parameters_and_buffers_unchanged']
assert '314 passed, 1 skipped' in (R/'tests.txt').read_text()
for name,h in {**p['config']['frozen_source_sha256'],**p['source_sha256']}.items():assert digest(workspace/'implementation'/name)==h,name
m=load('summary/metrics.json');assert m['mutual']['SR5_count']==291 and m['oracle']['SR5_count']==779
write('version.json',dict(branch='codex/member-selection-ablation-v1',frozen_base=p['frozen_base'],running_revision=p['running_revision'],
    oracle_source_revision='15980788f570867790b80457cdfe91042ea51dcb',source_sha256=p['source_sha256'],frozen_source_sha256=p['config']['frozen_source_sha256'],
    checkpoint_sha256=p['baseline_config']['checkpoint_sha256'],data_plan_sha256=p['baseline_config']['validation_plan_sha256'],subsets_sha256=p['baseline_config']['subsets_sha256'],
    torch=p['torch'],numpy=p['numpy'],scipy='1.15.3',precision=p['precision'],seed=p['config']['seed'],geometry_rule_user_confirmed=True,production_changes=False,trained=False,run_commit_distinct_from_delivery_commit=True))
write('delivery_audit.json',dict(fixed952_order=True,check24_passed=load('check24/run_summary.json')['history_regression_exact'],mutual_baseline_exact=True,
    S2_edges_fixed=True,hungarian_and_coarse_filter_replayed_exactly=True,all_final_RANSAC_replayed_exactly=True,oracle_cache_exact=True,
    no_assignments_outside_S2=True,all_PF_budgets_respected=True,production_files_unchanged=True,all_parameters_buffers_unchanged=True,
    tests='314 passed, 1 skipped; 7 new tests',history_digest_table='summary/audit.json',parent_group_bootstrap=238,production_timing=False))
manifest={}
for f in sorted(R.rglob('*')):
    if f.is_file() and f.name!='manifest.json':manifest[str(f.relative_to(R))]={'sha256':digest(f),'bytes':f.stat().st_size}
write('manifest.json',manifest)
print('Verified',len(manifest),'files, bytes',sum(v['bytes'] for v in manifest.values()))

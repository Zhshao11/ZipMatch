"""Local provenance and manifest verification, no inference."""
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
run=load('full952/run_summary.json');p=run['provenance'];audit=load('summary/audit.json');m=load('summary/metrics.json')
assert run['pairs']==952 and run['indices']==list(range(952)) and audit['all_passed']
assert run['all_exact_quotas'] and run['all_baseline_oracle_regressions_exact'] and run['all_parameters_buffers_unchanged']
assert len(list((R/'full952/pairs').glob('*.json.gz')))==952
assert '320 passed, 1 skipped' in (R/'tests.txt').read_text()
for name,h in {**p['config']['frozen_source_sha256'],**p['source_sha256']}.items():assert digest(workspace/'implementation'/name)==h,name
assert digest(R/'summarize.py')==audit['summary_code_sha256']
assert m['E0']['SR5_count']==291 and m['E2']['SR5_count']==779
assert len({m[k]['selected_pairs'] for k in ['E0','E1','E2','E3']})==1
assert m['E0']['G']==857239 and m['E0']['covered_G']==105012
write('version.json',dict(branch='codex/oracle-ranking-controls-v1',frozen_base=p['frozen_base'],running_revision=p['running_revision'],source_sha256=p['source_sha256'],frozen_source_sha256=p['config']['frozen_source_sha256'],checkpoint_sha256=p['baseline_config']['checkpoint_sha256'],data_plan_sha256=p['baseline_config']['validation_plan_sha256'],fixed24_sha256=p['baseline_config']['subsets_sha256'],torch=p['torch'],numpy=p['numpy'],precision=p['precision'],seed=p['config']['seed'],production_changes=False,trained=False,run_commit_distinct_from_later_delivery_commit=True))
write('delivery_audit.json',dict(pairs=952,check24_passed=load('check24/run_summary.json')['all_exact_quotas'],all_four_exact_quotas=True,all_original_S2_edges_fixed=True,E0_original_B_exact=True,E2_original_Oracle_exact=True,all_member_quality_and_spatial_coverage_recomputed=True,all_final_RANSAC_replayed_exact=True,frozen_production_source_unchanged=True,all_parameters_buffers_unchanged=True,member_quality_scope='pre-refinement; unique pairs and unique endpoints',GT_only_E1_E2_and_metrics=True,parent_groups=238,bootstrap_resamples=2000,tests='320 passed, 1 skipped; 6 new tests',production_timing=False))
manifest={}
for f in sorted(R.rglob('*')):
    if f.is_file() and f.name!='manifest.json':manifest[str(f.relative_to(R))]={'sha256':digest(f),'bytes':f.stat().st_size}
write('manifest.json',manifest)
print('Verified',len(manifest),'files; bytes',sum(v['bytes'] for v in manifest.values()))

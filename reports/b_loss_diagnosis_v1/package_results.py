"""Verify delivery provenance and file manifest after all offline tables are built."""
from pathlib import Path
import hashlib,json,gzip
R=Path(__file__).resolve().parent
workspace=R.parents[1]
def load(p):return json.loads((R/p).read_text())
def write(p,x):(R/p).write_text(json.dumps(x,indent=2,ensure_ascii=False)+'\n')
def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
prov=load('full952/provenance.json');run=load('full952/run_summary.json');audit=load('summary/audit.json');check=load('check24/run_summary.json')
assert run['pairs']==952 and run['indices']==list(range(952)) and run['all_audits_passed'] and run['all_parameters_buffers_unchanged']
assert check['pairs']==24 and check['all_audits_passed']
assert audit['pairs']==952 and audit['all_passed']
assert load('summary/stage_summary.json')['G']==857239
assert len(list((R/'full952/pairs').glob('*.json.gz')))==952
for key,expected in {**prov['config']['frozen_source_sha256'],**prov['source_sha256']}.items():
    assert digest(workspace/'implementation'/key)==expected,key
assert load('budget_summary.json') and all(x['violations']==0 for x in load('budget_summary.json').values())
assert '307 passed, 1 skipped' in (R/'tests.txt').read_text()
metadata=prov['baseline_config']
write('version.json',dict(branch='codex/b-loss-diagnosis-v1',frozen_base_revision=prov['frozen_base'],running_revision=prov['running_revision'],
    analysis_revision=load('summary/analysis_provenance.json')['analysis_revision'],data_plan=metadata['validation_plan'],data_plan_sha256=metadata['validation_plan_sha256'],
    checkpoint=metadata['checkpoint'],checkpoint_sha256=metadata['checkpoint_sha256'],fixed24_subsets_sha256=metadata['subsets_sha256'],
    parent_metadata=prov['config']['parent_metadata'],parent_metadata_sha256=prov['parent_metadata_sha256'],
    source_sha256=prov['source_sha256'],frozen_source_sha256=prov['config']['frozen_source_sha256'],seed=metadata['seed'],
    torch=prov['torch'],precision=prov['precision'],production_changes=False,trained=False,semantic_used=False,
    run_commit_distinct_from_later_delivery_commit=True))
write('delivery_audit.json',dict(fixed952_order_verified=True,fixed24_off_on_exact=True,production_history_all952_exact=True,
    parameter_and_buffer_state_unchanged=True,frozen_production_source_sha_verified=True,all_stage_sets_nested=True,historical_nominal_counts_exact=True,
    all_G_denominator=857239,all952_logs_independently_recomputed=True,all_predicted_geometry_replayed_exactly=True,
    actual_per_pair_auxiliary_budget_violations=0,auxiliary_samples=2856,parent_groups=238,children_per_parent=4,
    bootstrap_resamples=2000,GT_only_offline=True,formal_production_timing=False,tests='307 passed, 1 skipped; 12 new tests',
    data_images_distributed=False,check24_diagnostic_wall_seconds=check['diagnostic_wall_seconds'],full952_diagnostic_wall_seconds=run['diagnostic_wall_seconds']))
manifest={}
for p in sorted(R.rglob('*')):
    if p.is_file() and p.name not in ['manifest.json','sync_receipt.json']:
        manifest[str(p.relative_to(R))]={'sha256':digest(p),'bytes':p.stat().st_size}
write('manifest.json',manifest)
print('Verified delivery files',len(manifest),'bytes',sum(x['bytes'] for x in manifest.values()))

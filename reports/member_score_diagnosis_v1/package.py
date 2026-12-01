"""Verify saved deliveries and inventory every artifact without rerunning inference."""
from pathlib import Path
import hashlib
import json

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent.parent / 'implementation'


def load(name):
    return json.loads((ROOT / name).read_text())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(name, value):
    (ROOT / name).write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')


full = load('full952/run_summary.json')
gate = load('check24/run_summary.json')
audit = load('summary/audit.json')
p = full['provenance']
require(full['pairs'] == 952 and full['indices'] == list(range(952)), '952 list mismatch')
require(gate['pairs'] == 24, 'Missing 24-pair gate')
require(len(list((ROOT / 'full952/pairs').glob('*.json.gz'))) == 952, 'Incomplete pair logs')
for r in [full, gate]:
    require(r['all_explicit_audits_passed'] and r['all_parameters_buffers_unchanged'], 'Run audits failed')
require(audit['pairs'] == 952 and audit['all_explicit_audits_passed'], 'Independent replay failed')
require(all(r['all_passed'] for r in audit['checks']), 'Per-pair replay failed')
require(sha(ROOT / 'summarize.py') == audit['source_sha256'], 'Summary source changed after replay')
require(load('config.json') == p['config'], 'Delivery config differs')
for name, digest in {**p['config']['frozen_source_sha256'], **p['source_sha256']}.items():
    require(sha(SOURCE / name) == digest, 'Local source differs: ' + name)
require('347 passed, 1 skipped' in (ROOT / 'tests.txt').read_text(), 'Unexpected tests')
write('version.json', dict(
    frozen_base=p['frozen_base'], running_revision=p['running_revision'],
    B_G_cached_run_revision=p['B_G_cached_run_revision'],
    branch='codex/member-score-diagnosis-v1', source_sha256=p['source_sha256'],
    frozen_source_sha256=p['config']['frozen_source_sha256'],
    config_sha256=p['config_sha256'], summary_source_sha256=audit['source_sha256'],
    summary_analysis_revision=audit['analysis_revision'],
    checkpoint_sha256=p['baseline_config']['checkpoint_sha256'],
    validation_plan_sha256=p['baseline_config']['validation_plan_sha256'],
    subsets_sha256=p['baseline_config']['subsets_sha256'],
    seed=p['baseline_config']['seed'], precision=p['precision'],
    device=p['device'], torch=p['torch'], production_timing=False,
    result_commit_note='Results commit is distinct from inference revision; see Git history.'
))
write('delivery_audit.json', dict(
    pairs=952, small_sample_gate_pairs=24, independent_replay_pairs=952,
    all_explicit_audits_passed=True, exact_objective_tolerance=0,
    exact_G_Gkeep_ge_D_Dkeep_ge_B=True, fixed_K_and_D_domain_quotas=True,
    original_E_scores_B_G_caches_verified=True,
    default_B_context_on_off_exact_check24=True, frozen_state_unchanged=True,
    source_hashes_match=True, summary_source_matches_actual_replay=True,
    tests=dict(passed=347, skipped=1, newly_added=14),
    figures=['mechanism_summary.png', *sorted(p.name for p in ROOT.glob('case_*.png'))],
    implemented=True, unit_tested=True, full952_completed=True,
    not_verified=['Independent unused evaluation data', 'Upper-scene cluster identity',
                  'Any proposed score calibration or allocation improvement',
                  'Joint quota solving with shared endpoints (explicitly rejected)',
                  'Production latency or deployment benefit'],
    production_algorithm_changed=False, training_performed=False
))
entries = {str(f.relative_to(ROOT)): dict(bytes=f.stat().st_size, sha256=sha(f))
           for f in sorted(ROOT.rglob('*'))
           if f.is_file() and f.name != 'manifest.json' and '__pycache__' not in f.parts}
write('manifest.json', dict(algorithm='sha256', files=entries,
                           exclusions=['manifest.json itself', '__pycache__']))
print('Verified', len(entries), 'artifacts;', sum(x['bytes'] for x in entries.values()), 'bytes')

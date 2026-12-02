"""Optional composite Q_full diagnostic, never imported by the ten-method run.

Unlike Q, this constructs the LOCAL frontier from q_dual. It cannot be relabeled
as a fair cross-domain-only control. Returned records retain ORIGINAL scores.
"""
from .allocation_strategies import competition_statistics
from .cross_domain_allocation import build_tables,allocation_dp
from .member_score_diagnosis import require


def solve_q_full(edges,baseline,coordinates,settings):
    comp=competition_statistics(edges,settings['tau'])
    emap={(r['source'],r['target']):r for r in edges}
    qedges=[dict(r,score=float(comp['dual'][i])) for i,r in enumerate(edges)]
    qmap={(r['source'],r['target']):r for r in qedges}
    qbaseline=[qmap[(r['source'],r['target'])] for r in baseline]
    data=build_tables(qedges,qbaseline,coordinates)
    value,counts,mask=allocation_dp(data['tables'],len(baseline),'raw')
    selected=[emap[(r['source'],r['target'])] for i,r in enumerate(data['ordered']) if mask&(1<<(len(data['ordered'])-1-i))]
    require(len(selected)==len(baseline) and len({r['source'] for r in selected})==len({r['target'] for r in selected})==len(selected),'Q_full K/one-to-one violated')
    return dict(selected_records=selected,cardinality=len(selected),domain_counts=list(counts),
                objective_numerator=value,objective_exponent=data['exponent'],
                label='Q_full: composite local selection + cross-domain allocation; excluded from main fair comparison',
                GT_used=False,raw_scores_preserved=True,tau=settings['tau'])

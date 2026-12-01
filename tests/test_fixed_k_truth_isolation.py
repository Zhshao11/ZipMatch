"""Changing/removing offline truth cannot alter exact fixed-K decisions."""
import numpy as np
from sglm.fixed_k_matching import solve_fixed_k
from sglm.evaluation import evaluate_transform


def test_changed_and_removed_evaluation_truth_leave_selection_identical():
    edges=[dict(source=0,target=0,score=.7),dict(source=0,target=1,score=.9),
           dict(source=1,target=0,score=.8),dict(source=1,target=1,score=.6)]
    original=solve_fixed_k(edges,2)
    probes=np.array([[0.,0.],[20.,0.],[0.,20.],[20.,20.]])
    fitted=np.eye(2,3)
    outcomes=[]
    for truth in [probes,probes+np.array([50.,0.]),None]:
        if truth is not None:outcomes.append(evaluate_transform(fitted,probes,truth,thresholds=(3,5)))
        decision=solve_fixed_k(edges,2)
        assert decision.selected_records==original.selected_records
        assert decision.objective_numerator==original.objective_numerator
        assert decision.denominator_exponent==original.denominator_exponent
    assert outcomes[0]['success']['5'] is True and outcomes[1]['success']['5'] is False

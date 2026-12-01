"""GT-free alternative selection on the frozen S2 edge graph; opt-in experiment."""
import numpy as np
from scipy.optimize import linear_sum_assignment
from .b_loss_diagnosis import filter_records
from .evaluation import estimate_from_correspondences


def hungarian_records(edges,p_max=1024,f_max=1024):
    """Global maximum sum raw similarity, absent edges forbidden, dummy reject=0.

    Sorted IDs and SciPy's deterministic rectangular solver resolve ties without
    adding score perturbations. No original-feature global correlations computed.
    """
    allowed=[e for e in edges if e['allowed'] and np.isfinite(e['score'])]
    if not allowed:return []
    source=sorted({e['source'] for e in allowed});target=sorted({e['target'] for e in allowed})
    si={u:i for i,u in enumerate(source)};ti={v:i for i,v in enumerate(target)}
    weights=np.full((len(source),len(target)+len(source)),-1e12,dtype=np.float64)
    weights[:,len(target):]=0
    lookup={}
    for e in sorted(allowed,key=lambda e:(e['source'],e['target'],-e['score'],e['association'])):
        key=(si[e['source']],ti[e['target']])
        if key not in lookup:weights[key]=e['score'];lookup[key]=e
    row,col=linear_sum_assignment(weights,maximize=True)
    matched=[lookup[(i,j)] for i,j in zip(row,col) if (i,j) in lookup]
    return filter_records(matched,p_max,f_max)['final']


def coarse_geometry_filter(records,geometry_config,seed):
    """Existing full affine estimator on actual coarse grid points, no GT.

    Rejected/failed preliminary solve returns no points. No fallback to unfiltered
    records, no coordinate correction. Final estimator remains independent.
    """
    def xy(key):
        ids=np.array([r[key] for r in records],dtype=np.int64)
        return np.stack([ids%32,ids//32],-1)*8+3.5
    fit=estimate_from_correspondences(xy('source'),xy('target'),np.array([r['score'] for r in records]),
                                      geometry_config,seed=seed,include_inlier_indices=True)
    indices=fit.get('inlier_indices',[]) if fit['success'] else []
    kept=[records[i] for i in indices]
    return kept,dict(input_points=len(records),output_points=len(kept),rejected=len(records)-len(kept),
                     preliminary_estimation=fit,GT_used=False,coordinates_corrected=False)

"""One CPU-only native HiGHS lifetime per image pair; stdin/stdout JSON only."""
import json
import sys
import time


def main():
    begin=time.perf_counter()
    # Imports are inside the measured child budget, without Torch/CUDA.
    from .cross_domain_allocation import _solve_coverage_in_process
    data=json.load(sys.stdin)
    for t in data['tables']:t['options']={int(k):o for k,o in t['options'].items()}
    data['settings']=dict(data['settings'],time_limit_seconds=max(0.,data['settings']['time_limit_seconds']-(time.perf_counter()-begin)))
    result=_solve_coverage_in_process(**data)
    # NaN/Inf diagnostic bounds may occur on a solver timeout; store null.
    def clean(v):
        import math
        if isinstance(v,dict):return {k:clean(x) for k,x in v.items()}
        if isinstance(v,(tuple,list)):return [clean(x) for x in v]
        if isinstance(v,float) and not math.isfinite(v):return None
        return v
    print(json.dumps(clean(result),allow_nan=False))


if __name__=='__main__':main()

"""Explicit optional Q_full selection from a GT-free inference request JSON."""
import argparse,json
from pathlib import Path
from sglm.allocation_q_full import solve_q_full


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--request',required=True);ap.add_argument('--output',required=True);a=ap.parse_args()
    request=json.loads(Path(a.request).read_text())
    if set(request)!={'edges','baseline','coordinates','settings'}:raise ValueError('Q_full accepts inference-only request fields, no evaluation payload')
    request['coordinates']={side:{int(k):v for k,v in values.items()} for side,values in request['coordinates'].items()}
    result=solve_q_full(**request)
    with Path(a.output).open('x') as f:json.dump(result,f,indent=2,allow_nan=False)


if __name__=='__main__':main()

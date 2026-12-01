"""Check unchanged member pairs and score/error structure in saved results."""
from pathlib import Path
from collections import Counter
import json,gzip,csv
import numpy as np
R=Path(__file__).resolve().parent;counts=Counter();deltas=[];perpair=[];domain_hist=Counter();negative_selected=0
for file in sorted((R/'full952/pairs').glob('*.json.gz')):
 with gzip.open(file,'rt') as f:r=json.load(f)
 old={(p['source_id'],p['target_id']):p for p in r['paths']['normal_B']['points']};new={(p['source_id'],p['target_id']):p for p in r['paths']['fixed_K']['points']};shared=old.keys()&new.keys();changed=0
 for key in shared:
  a,b=old[key],new[key];counts['shared_pairs']+=1
  exact=all(a[k]==b[k] for k in ['source','coarse_target','target','valid','member_score','association'])
  counts['shared_all_fields_exact']+=exact;changed+=not exact
  deltas.append(float(np.linalg.norm(np.asarray(a['target'])-np.asarray(b['target']))))
 negative_selected+=sum(p['member_score']<0 for p in new.values())
 for d in r['constraint_audit']['domains']:domain_hist[(d['normal'],d['fixed'])]+=1
 perpair.append(dict(index=r['index'],pair_id=r['pair_id'],shared=len(shared),changed_refinement_on_shared=changed))
with (R/'summary/shared_pair_refinement.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(perpair[0]));w.writeheader();w.writerows(perpair)
(R/'summary/shared_pair_refinement.json').write_text(json.dumps(dict(counts=dict(counts),target_delta_max_px=max(deltas,default=0),target_delta_p90_px=float(np.percentile(deltas,90)) if deltas else None,negative_edges_selected=negative_selected,domain_cardinality_transition_hist=[dict(normal=a,fixed=b,count=n) for (a,b),n in sorted(domain_hist.items())]),indent=2)+'\n')
print('Checked',counts['shared_pairs'],'shared pairs, exact',counts['shared_all_fields_exact'])

"""Extra saved-log E1/E2 set-difference audit and evidence-led interpretation."""
from pathlib import Path
from collections import Counter
import gzip,json,csv
import numpy as np
R=Path(__file__).resolve().parent
m=json.loads((R/'summary/metrics.json').read_text());s=json.loads((R/'summary/spatial_coverage.json').read_text());p=json.loads((R/'summary/paired_comparisons.json').read_text())
errors={'E1_only':[],'E2_only':[],'shared':[]};counts=Counter();correct_reuse=Counter();perpair=[]
for file in sorted((R/'full952/pairs').glob('*.json.gz')):
    with gzip.open(file,'rt') as f:r=json.load(f)
    G=set(map(tuple,r['G']));maps={name:{(row['source'],row['target']):error for row,error in zip(r['paths'][name]['selected_records'],r['paths'][name]['member_quality']['coarse_error_values_px'])} for name in ['E1','E2']}
    sets={name:set(v) for name,v in maps.items()};shared=sets['E1']&sets['E2'];only1=sets['E1']-sets['E2'];only2=sets['E2']-sets['E1'];assert len(only1)==len(only2)
    for key,pairs,source in [('E1_only',only1,'E1'),('E2_only',only2,'E2'),('shared',shared,'E1')]:
        errors[key].extend(maps[source][pair] for pair in pairs);counts[key]+=len(pairs);counts[key+'_nominal_correct']+=len(pairs&G)
    for name in ['E1','E2']:
        correct=sets[name]&G
        for side,index in [('source',0),('target',1)]:correct_reuse[name+'_'+side]+=len(correct)-len({x[index] for x in correct})
    perpair.append(dict(index=r['index'],pair_id=r['pair_id'],replaced_each_direction=len(only1),E1_only_correct=len(only1&G),E2_only_correct=len(only2&G),shared=len(shared),shared_correct=len(shared&G)))
result=dict(counts=dict(counts),nominal_correct_endpoint_reuse_slots=dict(correct_reuse),coarse_residual={name:dict(count=len(v),median=float(np.median(v)),p90=float(np.percentile(v,90)),mean=float(np.mean(v)),pass5=float(np.mean(np.array(v)<5))) for name,v in errors.items()})
(R/'summary/E1_E2_set_difference.json').write_text(json.dumps(result,indent=2)+'\n')
with (R/'summary/E1_E2_set_difference_per_pair.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(perpair[0]));w.writeheader();w.writerows(perpair)
summary=f'''已完成同一952对、逐样本相同实际名额的对照。**E1无一对一约束的SR@5为86.55%，高于E2的81.83%；E3描述子排序贪心为19.22%，低于原双向30.57%。** 因而既有Oracle的高SR不能归因于“贪心一对一”这个形式本身。

空间覆盖是本次的重要结果：E1/E2**名义正确点**的源凸包均值分别为{s['E1']['coverage_nominal_correct']['source']['hull_area_fraction']['mean']*100:.2f}%/{s['E2']['coverage_nominal_correct']['source']['hull_area_fraction']['mean']*100:.2f}%，目标为{s['E1']['coverage_nominal_correct']['target']['hull_area_fraction']['mean']*100:.2f}%/{s['E2']['coverage_nominal_correct']['target']['hull_area_fraction']['mean']*100:.2f}%，几乎相同。E2全部点覆盖更广，但这没有转化为更广的正确点支持，不能用全部匹配凸包解释Oracle效果。

E1/E2粗误差P90为{m['E1']['coarse_error_pooled']['p90']:.2f}/{m['E2']['coarse_error_pooled']['p90']:.2f}px；E1目标复用的名义正确边槽位为{correct_reuse['E1_target']}，因为名义G允许多源落入同一目标格子。一对一约束会排除这类关系，并在相同K下换入其他边。此处能够观察到误差尾部变化，但没有把SR差异完全归因于重复权重、量化多对一或空间覆盖中的单独一项。

'''
report=(R/'report.md').read_text();report=report.replace('# Oracle排序、一对一约束与成员质量诊断\n\n','# Oracle排序、一对一约束与成员质量诊断\n\n'+summary,1)
extra=f'''## E1/E2边集合替换的直接证据

两者共享{counts['shared']}条边，各自独有{counts['E1_only']}条边，逐样本替换数量严格相等。E1独有边的粗残差中位/P90为{result['coarse_residual']['E1_only']['median']:.4f}/{result['coarse_residual']['E1_only']['p90']:.4f}px；E2换入边为{result['coarse_residual']['E2_only']['median']:.4f}/{result['coarse_residual']['E2_only']['p90']:.4f}px。独有边中的名义正确数为{counts['E1_only_nominal_correct']}/{counts['E2_only_nominal_correct']}（E1/E2）。详细原始量见summary/E1_E2_set_difference.json与逐对CSV。这个比较支持“施加一对一后，为填满相同名额换入了更大误差边”的观察，不能把这些GT辅助选择结论直接推广到无GT生产匹配。

![SR、成员纯度、正确点覆盖与粗误差](quality_summary.png)

![名义正确端点的逐图归一化空间分布](spatial_heatmaps.png)

热图按每对名义正确的唯一源/目标端点归一化后平均，展示位置分布，和凸包面积不同；没有正确点的样本贡献零，未丢弃样本。颜色相近不代表精度、点数相同。E1/E2成功失败两方向各取最小index案例，避免只展示支持某个结论的样本。

'''
if (R/'coverage_cases.json').exists():
    for case in json.loads((R/'coverage_cases.json').read_text()):extra+=f"![{case['pair_id']}: E1={case['E1_success']}, E2={case['E2_success']}](coverage_case_{case['index']:04d}.png)\n\n"
report=report.replace('## 交付与版本',extra+'## 交付与版本',1)
report=report.replace('Purity Δpp [95%父图区间]','Purity逐对均值 Δpp [95%父图区间]')
(R/'report.md').write_text(report)
print('Interpreted matched E1/E2 edge differences')

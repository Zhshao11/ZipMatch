"""Offline audit, paired statistics and report of the five frozen ablations."""
import argparse,csv,gzip,hashlib,json,subprocess
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
from sglm.member_selection_ablation import hungarian_records,coarse_geometry_filter
from sglm.evaluation import estimate_from_correspondences,summarize_evaluations

PATHS=['mutual','hungarian','mutual_geometry','hungarian_geometry','oracle','hungarian_same_count']
LABELS={'mutual':'原始双向选择','hungarian':'匈牙利全局匹配','mutual_geometry':'双向选择 + 粗点几何筛选','hungarian_geometry':'匈牙利 + 粗点几何筛选','oracle':'真值辅助选择（Oracle）','hungarian_same_count':'辅助：匈牙利后截到原点数'}
def clean(x):
    if isinstance(x,dict):return {k:clean(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [clean(v) for v in x]
    if isinstance(x,np.generic):return clean(x.item())
    if isinstance(x,float) and not np.isfinite(x):return None
    return x
def write(path,value):path.write_text(json.dumps(clean(value),indent=2,ensure_ascii=False,allow_nan=False)+'\n')
def csvwrite(path,rows):
    with path.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def table(headers,rows):return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |',*['| '+' | '.join(map(str,r))+' |' for r in rows]])
def fmt(v):return '—' if v is None else f'{v:.4f}' if isinstance(v,(float,np.floating)) else str(v)
def read(path):
    with gzip.open(path,'rt') as f:return json.load(f)
def interval(records,path,seed=20261125):
    groups=defaultdict(list)
    for r in records:groups[r['parent_image_id']].append(r)
    keys=sorted(groups);sizes=np.array([len(groups[g]) for g in keys]);diff=np.array([sum(int(r['paths'][path]['evaluation']['success']['5'])-int(r['paths']['mutual']['evaluation']['success']['5']) for r in groups[g]) for g in keys])
    rng=np.random.default_rng(seed);ids=rng.integers(0,len(keys),(2000,len(keys)));v=diff[ids].sum(1)/sizes[ids].sum(1)*100
    return dict(delta_pp=diff.sum()/sizes.sum()*100,CI95_low=np.percentile(v,2.5),CI95_high=np.percentile(v,97.5),parents=len(keys),resamples=2000)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--input',required=True);ap.add_argument('--history',required=True);ap.add_argument('--output',required=True);a=ap.parse_args()
    root=Path(a.input);out=Path(a.output);out.mkdir(parents=True,exist_ok=False);run=json.loads((root/'run_summary.json').read_text());cfg=run['provenance']['baseline_config'];records=[];rows=[];audit=[];history_hashes={}
    for file in sorted((root/'pairs').glob('*.json.gz')):
        r=read(file);history_file=Path(a.history)/'full952/pairs'/file.name;old=read(history_file);history_hashes[file.name]=hashlib.sha256(history_file.read_bytes()).hexdigest()
        assert r['pair_id']==old['pair_id'] and r['fixed_S2']==old['paths']['B']['S2_domains']
        edges=old['paths']['B']['member_comparison_edges'];mutual=old['paths']['B']['S4_records'];hungarian=hungarian_records(edges)
        assert r['paths']['mutual']['selected_records']==mutual
        assert r['paths']['hungarian']['selected_records']==hungarian
        assert r['paths']['hungarian_same_count']['selected_records']==hungarian_records(edges,len(mutual),len(mutual))
        for origin in ['mutual','hungarian']:
            source=mutual if origin=='mutual' else hungarian
            kept,details=coarse_geometry_filter(source,cfg['fixed_geometry'],cfg['seed'])
            assert kept==r['paths'][origin+'_geometry']['selected_records'] and details==r['paths'][origin+'_geometry']['geometry_filter']
        # Oracle cache is exact, except the experiment's explicit name/source fields.
        oracle=old['gt_assisted']['B_diag_member_selection'];current=r['paths']['oracle']
        for key in oracle:
            if key!='name':assert oracle[key]==current[key],key
        for path,log in r['paths'].items():
            pts=[p for p in log['points'] if p['valid']]
            fit=estimate_from_correspondences([p['source'] for p in pts],[p['target'] for p in pts],np.array([p['member_score'] for p in pts]),cfg['fixed_geometry'],seed=cfg['seed'],include_inlier_indices=True)
            assert fit==log['estimation'],(r['pair_id'],path)
            ev=log['evaluation'];g=log['geometry'];filter_=log.get('geometry_filter')
            selected=log['selected_records'];allowed={(e['source'],e['target']) for e in edges if e['allowed']}
            assert {(e['source'],e['target']) for e in selected}<=allowed
            assert len(selected)<=1024 and len({e['source'] for e in selected})==len(selected)==len({e['target'] for e in selected})
            coarse_good=sum(x['before_px']<5 for x in log['points'])
            origin=r['paths']['mutual' if path=='mutual_geometry' else 'hungarian'] if path in ['mutual_geometry','hungarian_geometry'] else None
            origin_good=sum(x['before_px']<5 for x in origin['points']) if origin else None
            rows.append(dict(coarse_GT5_count=coarse_good,coarse_GT5_purity=coarse_good/len(log['points']) if log['points'] else None,pre_filter_coarse_GT5_count=origin_good,pre_filter_coarse_GT5_purity=origin_good/len(origin['points']) if origin and origin['points'] else None,index=r['index'],pair_id=r['pair_id'],parent_image_id=r['parent_image_id'],path=path,gt_assisted=path=='oracle',SR5=ev['success']['5'],SR3=ev['success']['3'],solved=ev['solved'],rmse_px=ev['rmse_px'],selected_members=len(selected),final_points=g['input_points'],GT3_points=g['gt_residual_inliers3'],GT5_points=g['gt_residual_inliers5'],GT5_purity=g['gt_residual_inlier_ratio5'],GT3_hull=g['gt3_source_coverage']['hull_area_fraction'],RANSAC_inliers=g['production_ransac_inliers'],fit_status=log['estimation']['status'],filter_input=filter_['input_points'] if filter_ else None,filter_output=filter_['output_points'] if filter_ else None,filter_status=filter_['preliminary_estimation']['status'] if filter_ else None))
        # Preserve just metrics/geometry for bootstrap, release full logs and edges.
        records.append(dict(index=r['index'],pair_id=r['pair_id'],parent_image_id=r['parent_image_id'],paths={k:{'evaluation':v['evaluation'],'geometry':v['geometry'],'geometry_filter':v.get('geometry_filter')} for k,v in r['paths'].items()}))
        audit.append(dict(index=r['index'],pair_id=r['pair_id'],history_equal=True,S2_exact=True,all_assignments_within_allowed_edges=True,hungarian_replay_exact=True,coarse_filter_replay_exact=True,final_RANSAC_replay_exact=True,oracle_cache_exact=True))
    assert len(records)==run['pairs']
    metrics={};results=[]
    for path in PATHS:
        data=[r for r in rows if r['path']==path];ev=[r['paths'][path]['evaluation'] for r in records];m=summarize_evaluations(ev)
        solved=[r['rmse_px'] for r in data if r['solved']]
        m.update(SR5_count=sum(r['SR5'] for r in data),solved_p90_rmse_px=float(np.percentile(solved,90)) if solved else None,mean_points=float(np.mean([r['final_points'] for r in data])),mean_GT5_points=float(np.mean([r['GT5_points'] for r in data])),mean_GT5_purity=float(np.mean([r['GT5_purity'] for r in data if r['GT5_purity'] is not None])) if any(r['GT5_purity'] is not None for r in data) else None,
            mean_GT3_hull=float(np.mean([r['GT3_hull'] for r in data])),fit_status_counts=dict(Counter(r['fit_status'] for r in data)),
            paired_improved=sum(not r['paths']['mutual']['evaluation']['success']['5'] and r['paths'][path]['evaluation']['success']['5'] for r in records),paired_worsened=sum(r['paths']['mutual']['evaluation']['success']['5'] and not r['paths'][path]['evaluation']['success']['5'] for r in records),
            paired_delta=interval(records,path),point_count_distribution=dict(min=min(r['final_points'] for r in data),median=float(np.median([r['final_points'] for r in data])),p90=float(np.percentile([r['final_points'] for r in data],90)),max=max(r['final_points'] for r in data)))
        if 'geometry' in path:
            m['preliminary_status_counts']=dict(Counter(r['filter_status'] for r in data));m['mean_filter_rejection_fraction']=float(np.mean([1-r['filter_output']/r['filter_input'] for r in data if r['filter_input']]))
            m['coarse_GT5_before_purity_micro']=sum(r['pre_filter_coarse_GT5_count'] for r in data)/sum(r['filter_input'] for r in data) if sum(r['filter_input'] for r in data) else None
            m['coarse_GT5_after_purity_micro']=sum(r['coarse_GT5_count'] for r in data)/sum(r['filter_output'] for r in data) if sum(r['filter_output'] for r in data) else None
            m['coarse_GT5_count_before']=sum(r['pre_filter_coarse_GT5_count'] for r in data);m['coarse_GT5_count_after']=sum(r['coarse_GT5_count'] for r in data)
        metrics[path]=m
        results.append(dict(path=path,label=LABELS[path],gt_assisted=path=='oracle',SR5_count=m['SR5_count'],total=len(records),SR5_pct=m['success_rate@5px']*100,delta_pp=m['paired_delta']['delta_pp'],CI95_low=m['paired_delta']['CI95_low'],CI95_high=m['paired_delta']['CI95_high'],solved=m['solved_pairs'],failed=m['failed_pairs'],median_rmse_px=m['solved_median_rmse_px'],p90_rmse_px=m['solved_p90_rmse_px'],mean_points=m['mean_points'],mean_GT5_points=m['mean_GT5_points'],mean_GT5_purity=m['mean_GT5_purity'],paired_improved=m['paired_improved'],paired_worsened=m['paired_worsened']))
    write(out/'metrics.json',metrics);csvwrite(out/'metrics.csv',results);csvwrite(out/'per_pair.csv',rows)
    write(out/'audit.json',dict(pairs=len(records),all_passed=True,checks=audit,input_history_pair_sha256=history_hashes,summary_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),source_revision=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),production_timing=False))
    mainrows=results[:5]
    quality=table(['选择方法','SR@5px','相对双向 Δpp [父图95%区间]','平均最终点数','求解失败数'],[[r['label'],f"{r['SR5_pct']:.2f}% ({r['SR5_count']}/{r['total']})",f"{r['delta_pp']:+.2f} [{r['CI95_low']:+.2f},{r['CI95_high']:+.2f}]",fmt(r['mean_points']),r['failed']] for r in mainrows])
    extra=results[-1];h=metrics['hungarian'];b=metrics['mutual'];mg=metrics['mutual_geometry'];hg=metrics['hungarian_geometry']
    details=table(['方法','RMSE中位/P90 px（仅求解成功）','平均GT5点/纯度','配对SR5改善/恶化'],[[r['label'],fmt(r['median_rmse_px'])+'/'+fmt(r['p90_rmse_px']),fmt(r['mean_GT5_points'])+'/'+fmt(r['mean_GT5_purity']),str(r['paired_improved'])+'/'+str(r['paired_worsened'])] for r in mainrows])
    report=f'''# 固定S2成员选择消融

本轮具体定义下，原始双向选择的SR@5高于另外三种非真值替代；匈牙利增加了点数但未改善配准，粗点几何筛选提高纯度同时丢失大量可用点。Oracle只作真值辅助诊断。

完成同一952对固定验证。生产B保持不变，没有训练、语义或参数搜索；正式运行提交 `{run['provenance']['running_revision']}`，新分支codex/member-selection-ablation-v1。主比较只改变成员选择/用户确认的粗点几何筛选，固定2×2表示、原S2候选域、原描述子/细特征、P/F=1024、原精定位及最终仿射RANSAC。

{quality}

{details}

![SR与实际点数](ablation.png)

## 精确定义

1. 原双向选择：局部成员互NN，原非负/非零过滤及冲突/P/F。所有952对与既有B成员ID、分数、点、RANSAC矩阵/内点和SR逐样本零差异。
2. 匈牙利：原S2允许边上的**全局原始相似度之和最大化**，不是全图开放匹配。不存在的边禁止，增加0权重dummy拒配，源/目标各最多一次；排序ID+SciPy1.15.3确定性求解，不加扰动分数。当前S2域互不相交，故全局问题可分解为各候选域最优，不能修复S2漏召回。仍用原成员相似度作分数，未与代表概率相乘。
3–4. 几何一致性：按用户确认，在成员选择后、精定位前，对真实粗成员格点运行**原完整仿射RANSAC**，原3px阈值、min6内点、5000迭代、confidence .999、seed20261125；只保留粗估计内点、不修坐标。预求解失败则全部拒绝，无回退；之后仍原LocalCorrelation和原最终RANSAC。本实验多一次几何估计，未宣称零成本。
5. Oracle：精确复用上一轮 `B_diag_member_selection`（运行提交15980788f570867790b80457cdfe91042ea51dcb），同S2/同原边，真值粗连续残差贪心一对一、原非负/非零过滤，点数≤原双向实际点数。仅输入真实成员网格坐标到原精定位；连续GT只辅助选择。它是诊断参照，不是可部署方法或严格上界，不能把81.83%称已实现的精度。

P/F全局上限各1024；匈牙利可能输出更多点，**主五组并非等实际点数**，因此同时报告实际点数和GT5纯度。S2/E/C和相似度比较量完全固定。Oracle cap更紧，最多原双向实际点数。追加匈牙利后按原score截到双向实际点数的辅助结果：SR@5={extra['SR5_pct']:.2f}% ({extra['SR5_count']}/{extra['total']})，平均点数{extra['mean_points']:.4f}，Δ={extra['delta_pp']:+.2f}pp；这只是截断对照，**不是带固定基数约束的匈牙利最优解**。

## 如何解释

匈牙利选择优化的是“相似度总和”，不是几何正确性；它会接纳互NN原本拒绝的边，更多点不保证更高SR。此处需结合GT5数量、纯度和等点数辅助结果解释，不能把结果概括成所有全局匹配无效。

粗点几何筛选的预估计状态分别为：双向{mg['preliminary_status_counts']}；匈牙利{hg['preliminary_status_counts']}。平均删除输入比例分别{mg['mean_filter_rejection_fraction']*100:.2f}%/{hg['mean_filter_rejection_fraction']*100:.2f}%。筛选前/后粗点GT5纯度（池化）为：双向{fmt(mg['coarse_GT5_before_purity_micro'])}→{fmt(mg['coarse_GT5_after_purity_micro'])}，匈牙利{fmt(hg['coarse_GT5_before_purity_micro'])}→{fmt(hg['coarse_GT5_after_purity_micro'])}；对应粗GT5点保留数为双向{mg['coarse_GT5_count_after']}/{mg['coarse_GT5_count_before']}、匈牙利{hg['coarse_GT5_count_after']}/{hg['coarse_GT5_count_before']}。固定粗网格步长8px、仿射拟合残差和连续真值残差不同；粗点RANSAC可能支持错误但内部一致的点，删除之后原精定位无法找回。此为机制解释假设，不据本实验断言全部几何一致性规则无效，也不为改善验证结果调整3px。

SR5配对改善/恶化已单列；失败全部留在952分母。SR@5为既有固定16×16可见probe上的变换RMSE严格<5px，不是点级GT5通过率。RMSE分位数只含成功求解者（包括未达到5px成功标准者）；GT5指输出预测点连续真值残差<5px。所有阈值与实验定义在正式运行前固定。

95%区间为238个已核验分发512父图的配对cluster bootstrap（每父图4patch，2000次、seed20261125）；不是952独立样本推断。未知上级卫星scene相关性未消除，区间不能证明因果或可部署收益。Oracle缓存历史与新结果的来源版本分别保留。

## 验证和交付

314 passed、1 skipped（新增7项）；穷举3×3局部例验证匈牙利目标全局最优，另测禁止边/矩形/拒配/并列/预算、粗RANSAC失败空集和无GT签名。原生产源码SHA、输入权重及清单SHA未改；模型参数/BN buffer前后零变化。

先24门禁、再952；每对日志保存所有方法点、成员ID、分数、预几何/最终几何和失败，另有等点数辅助组。离线报告逐样本重算匈牙利、预筛选和全部最终RANSAC，零容差核验，正常B和Oracle精确匹配上一轮日志。测试skip为既有环境缺transformers的teacher模块，未下载模型。

运行/接口及Review见 [REPRODUCE_zh.md](REPRODUCE_zh.md)。逐样本表见 [summary/per_pair.csv](summary/per_pair.csv)，完整计数、配对变化和点数分布见 [summary/metrics.json](summary/metrics.json)，原始gzip结果见full952/pairs。代码新增5文件：sglm/member_selection_ablation.py、scripts/ablate_member_selection.py、tests/test_member_selection_ablation.py、configs/member_selection_ablation_v1.json、docs/MEMBER_SELECTION_ABLATION_zh.md；未编辑旧生产算法。依赖既有SciPy/Torch/OpenCV，无新权重。旁路实验耗时不作为生产延迟。

完成本轮消融后停止，不将任何新选择器替换生产B，不调参、不训练。
'''
    (out.parent/'report.md').write_text(report)
    print(quality)

if __name__=='__main__':main()

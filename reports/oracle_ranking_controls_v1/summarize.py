"""Pure log audit and member-quality/coverage report for exact-quota E0-E3."""
import argparse,csv,gzip,hashlib,json,subprocess
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
from sglm.oracle_ranking_controls import gt_rank_without_uniqueness,descriptor_rank_greedy,member_quality
from sglm.b_loss_offline import greedy_member_diagnosis,residuals
from sglm.evaluation import estimate_from_correspondences,summarize_evaluations

PATHS=['E0','E1','E2','E3']
LABELS={'E0':'原始双向选择','E1':'GT误差排序，无一对一','E2':'GT误差排序，贪心一对一','E3':'描述子排序，贪心一对一'}

def read(p):
    with gzip.open(p,'rt') as f:return json.load(f)
def clean(v):
    if isinstance(v,dict):return {k:clean(x) for k,x in v.items()}
    if isinstance(v,(tuple,list)):return [clean(x) for x in v]
    if isinstance(v,np.generic):return clean(v.item())
    if isinstance(v,float) and not np.isfinite(v):return None
    return v
def write(p,v):p.write_text(json.dumps(clean(v),indent=2,ensure_ascii=False,allow_nan=False)+'\n')
def csvwrite(p,rows):
    with p.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def stats(v):
    x=np.asarray([x for x in v if x is not None],dtype=float)
    return dict(n=len(x),mean=float(x.mean()) if len(x) else None,median=float(np.median(x)) if len(x) else None,p10=float(np.percentile(x,10)) if len(x) else None,p90=float(np.percentile(x,90)) if len(x) else None)
def ratio(a,b):return a/b if b else None
def fmt(v):return '—' if v is None else f'{v:.4f}' if isinstance(v,(float,np.floating)) else str(v)
def pct(v):return '—' if v is None else f'{100*v:.2f}%'
def table(h,rows):return '\n'.join(['| '+' | '.join(h)+' |','| '+' | '.join(['---']*len(h))+' |',*['| '+' | '.join(map(str,r))+' |' for r in rows]])


def paired_bootstrap(records,first,second,extract,scale=1):
    groups=defaultdict(list)
    for r in records:groups[r['parent_image_id']].append(r)
    keys=sorted(groups);n=np.array([len(groups[k]) for k in keys],float)
    sums=np.array([sum(extract(r[first])-extract(r[second]) for r in groups[k]) for k in keys],float)
    rng=np.random.default_rng(20261125);idx=rng.integers(0,len(keys),(2000,len(keys)))
    values=sums[idx].sum(1)/n[idx].sum(1)*scale
    return dict(delta=float(sums.sum()/n.sum()*scale),CI95_low=float(np.percentile(values,2.5)),CI95_high=float(np.percentile(values,97.5)),parent_groups=len(keys),resamples=2000)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--input',required=True);ap.add_argument('--history',required=True);ap.add_argument('--output',required=True);a=ap.parse_args()
    root=Path(a.input);out=Path(a.output);out.mkdir(parents=True,exist_ok=False);run=json.loads((root/'run_summary.json').read_text());cfg=run['provenance']['baseline_config'];records=[];pairrows=[];coverage_rows=[];audit=[];errors=defaultdict(list);correct_errors=defaultdict(list);histograms=defaultdict(Counter)
    for f in sorted((root/'pairs').glob('*.json.gz')):
        r=read(f);oldfile=Path(a.history)/'full952/pairs'/f.name;old=read(oldfile)
        assert hashlib.sha256(oldfile.read_bytes()).hexdigest()==r['history_sha256']
        assert r['pair_id']==old['pair_id'] and r['fixed_S2']==old['paths']['B']['S2_domains']
        G=set(map(tuple,r['G']));covered=set(map(tuple,r['covered_G']));assert G==set(map(tuple,old['G']))
        edges=old['paths']['B']['member_comparison_edges'];quota=r['common_quota'];matrix=np.array(r['A_forward'],np.float32)
        expected={'E0':old['paths']['B']['S4_records'],'E1':gt_rank_without_uniqueness(edges,matrix,quota),'E2':greedy_member_diagnosis(edges,matrix,quota),'E3':descriptor_rank_greedy(edges,quota)}
        assert expected['E2']==old['gt_assisted']['B_diag_member_selection']['selected_records']
        compact=dict(index=r['index'],pair_id=r['pair_id'],parent_image_id=r['parent_image_id'])
        for name in PATHS:
            log=r['paths'][name];selection=log['selected_records'];q=log['member_quality']
            assert selection==expected[name] and len(selection)==quota
            assert len({(x['source'],x['target']) for x in selection})==quota
            if name!='E1':assert len({x['source'] for x in selection})==len({x['target'] for x in selection})==quota
            assert json.loads(json.dumps(clean(member_quality(selection,G,matrix,covered))))==q
            points=log['points'];valid=[p for p in points if p['valid']]
            assert len(points)==quota
            assert np.allclose(residuals([p['source'] for p in points],[p['coarse_target'] for p in points],matrix),q['coarse_error_values_px'],atol=1e-10,rtol=0)
            fit=estimate_from_correspondences([p['source'] for p in valid],[p['target'] for p in valid],np.array([p['member_score'] for p in valid]),cfg['fixed_geometry'],seed=cfg['seed'],include_inlier_indices=True)
            assert fit==log['estimation']
            if name=='E0':assert log['evaluation']==old['paths']['B']['evaluation']
            if name=='E2':assert log['evaluation']==old['gt_assisted']['B_diag_member_selection']['evaluation'] and log['points']==old['gt_assisted']['B_diag_member_selection']['points']
            errors[name].extend(q['coarse_error_values_px']);correct_errors[name].extend(x for x,ok in zip(q['coarse_error_values_px'],q['nominal_correct_mask']) if ok)
            for side in ['source','target']:histograms[(name,side)].update(q[side+'_reuse']['multiplicity_hist'])
            pairrows.append(dict(index=r['index'],pair_id=r['pair_id'],parent_image_id=r['parent_image_id'],experiment=name,quota=quota,selected=q['selected_pairs'],G=q['G'],covered_G=q['covered_G'],correct=q['nominal_correct_pairs'],purity=q['nominal_purity'],recall_global=q['nominal_recall_global'],recall_within_S2=q['nominal_recall_within_S2'],unique_source=q['source_reuse']['unique_count'],unique_target=q['target_reuse']['unique_count'],source_reuse_slots=q['source_reuse']['reuse_slots'],target_reuse_slots=q['target_reuse']['reuse_slots'],source_max_multiplicity=q['source_reuse']['max_multiplicity'],target_max_multiplicity=q['target_reuse']['max_multiplicity'],coarse_error_mean=q['coarse_error_all']['mean_px'],coarse_error_median=q['coarse_error_all']['median_px'],coarse_error_p90=q['coarse_error_all']['p90_px'],coarse_pass3=q['coarse_error_all']['pass3'],coarse_pass5=q['coarse_error_all']['pass5'],final_points=len(valid),SR3=log['evaluation']['success']['3'],SR5=log['evaluation']['success']['5'],solved=log['evaluation']['solved'],rmse_px=log['evaluation']['rmse_px']))
            for subset in ['coverage_all','coverage_nominal_correct','coverage_coarse_GT3','coverage_coarse_GT5']:
                for side in ['source','target']:
                    c=q[subset][side]
                    coverage_rows.append(dict(index=r['index'],pair_id=r['pair_id'],parent_image_id=r['parent_image_id'],experiment=name,subset=subset,side=side,unique_endpoints=c['count'],hull_area_fraction=c['hull_area_fraction'],grid_4x4_occupied=c['grid_4x4_occupied'],rank=c['rank'],near_collinear=c['near_collinear'],minor_major_singular_ratio=c.get('minor_major_singular_ratio'),bbox_x=c.get('bbox_span_fraction_xy',[None,None])[0],bbox_y=c.get('bbox_span_fraction_xy',[None,None])[1]))
            compact[name]=dict(evaluation=log['evaluation'],quality=q,geometry=log['geometry'])
        records.append(compact);audit.append(dict(index=r['index'],pair_id=r['pair_id'],quota=quota,all_four_exact_quota=True,selection_replay_exact=True,member_quality_recomputed_exact=True,all_final_geometry_replayed_exact=True,E0_E2_history_exact=True))
    assert len(records)==run['pairs']
    metrics={};summaryrows=[];spatial={}
    for name in PATHS:
        qs=[r[name]['quality'] for r in records];es=[r[name]['evaluation'] for r in records];m=summarize_evaluations(es)
        denom=sum(q['selected_pairs'] for q in qs);correct=sum(q['nominal_correct_pairs'] for q in qs);gd=sum(q['G'] for q in qs);cd=sum(q['covered_G'] for q in qs)
        m.update(SR5_count=sum(e['success']['5'] for e in es),SR3_count=sum(e['success']['3'] for e in es),solved_p90_rmse_px=stats([e['rmse_px'] for e in es])['p90'],selected_pairs=denom,correct_pairs=correct,G=gd,covered_G=cd,
                 purity_micro=ratio(correct,denom),recall_global_micro=ratio(correct,gd),recall_within_S2_micro=ratio(correct,cd),
                 purity_macro=stats([q['nominal_purity'] for q in qs]),recall_global_macro=stats([q['nominal_recall_global'] for q in qs]),recall_within_S2_macro=stats([q['nominal_recall_within_S2'] for q in qs]),
                 quota_distribution=stats([q['selected_pairs'] for q in qs]),
                 coarse_error_pooled=dict(count=len(errors[name]),mean=float(np.mean(errors[name])) if errors[name] else None,median=float(np.median(errors[name])) if errors[name] else None,p90=float(np.percentile(errors[name],90)) if errors[name] else None,pass3=float(np.mean(np.array(errors[name])<3)) if errors[name] else None,pass5=float(np.mean(np.array(errors[name])<5)) if errors[name] else None),
                 correct_coarse_error_pooled=stats(correct_errors[name]),
                 per_pair_coarse_error={k:stats([q['coarse_error_all'][k] for q in qs]) for k in ['mean_px','median_px','p90_px','pass3','pass5']},
                 endpoint_reuse={side:dict(unique_per_pair=stats([q[side+'_reuse']['unique_count'] for q in qs]),reuse_slots_total=sum(q[side+'_reuse']['reuse_slots'] for q in qs),reuse_fraction_micro=ratio(sum(q[side+'_reuse']['reuse_slots'] for q in qs),denom),max_multiplicity=max(q[side+'_reuse']['max_multiplicity'] for q in qs),multiplicity_hist=dict(histograms[(name,side)])) for side in ['source','target']},
                 paired_SR5_vs_E0=paired_bootstrap(records,name,'E0',lambda x:int(x['evaluation']['success']['5']),100))
        metrics[name]=m
        summaryrows.append(dict(experiment=name,label=LABELS[name],SR5_count=m['SR5_count'],SR5_pct=m['success_rate@5px']*100,mean_selected=m['quota_distribution']['mean'],purity_micro=m['purity_micro'],recall_global_micro=m['recall_global_micro'],recall_within_S2_micro=m['recall_within_S2_micro'],coarse_error_median=m['coarse_error_pooled']['median'],coarse_error_p90=m['coarse_error_pooled']['p90'],solved=m['solved_pairs'],failed=m['failed_pairs']))
        spatial[name]={}
        for subset in ['coverage_all','coverage_nominal_correct','coverage_coarse_GT3','coverage_coarse_GT5']:
            spatial[name][subset]={side:{metric:stats([r[name]['quality'][subset][side].get(metric) for r in records]) for metric in ['count','hull_area_fraction','grid_4x4_occupied','minor_major_singular_ratio']} for side in ['source','target']}
    paired={}
    for first,second in [('E1','E2'),('E2','E3'),('E3','E0')]:
        key=first+'-'+second
        paired[key]=dict(SR5_pp=paired_bootstrap(records,first,second,lambda x:int(x['evaluation']['success']['5']),100),purity_pp=paired_bootstrap(records,first,second,lambda x:x['quality']['nominal_purity'],100),
            correct_source_hull=paired_bootstrap(records,first,second,lambda x:x['quality']['coverage_nominal_correct']['source']['hull_area_fraction']),correct_target_hull=paired_bootstrap(records,first,second,lambda x:x['quality']['coverage_nominal_correct']['target']['hull_area_fraction']),
            SR5_cross=dict(both_success=sum(r[first]['evaluation']['success']['5'] and r[second]['evaluation']['success']['5'] for r in records),first_only=sum(r[first]['evaluation']['success']['5'] and not r[second]['evaluation']['success']['5'] for r in records),second_only=sum(not r[first]['evaluation']['success']['5'] and r[second]['evaluation']['success']['5'] for r in records),both_failure=sum(not r[first]['evaluation']['success']['5'] and not r[second]['evaluation']['success']['5'] for r in records)))
    # E1/E2 outcome strata relate quality and coverage without claiming mediation.
    group_rows=[]
    for first,second in [(True,True),(True,False),(False,True),(False,False)]:
        rr=[r for r in records if r['E1']['evaluation']['success']['5']==first and r['E2']['evaluation']['success']['5']==second]
        for name in ['E1','E2']:
            group_rows.append(dict(E1_success=first,E2_success=second,experiment=name,pairs=len(rr),mean_purity=stats([r[name]['quality']['nominal_purity'] for r in rr])['mean'],correct_source_hull=stats([r[name]['quality']['coverage_nominal_correct']['source']['hull_area_fraction'] for r in rr])['mean'],correct_target_hull=stats([r[name]['quality']['coverage_nominal_correct']['target']['hull_area_fraction'] for r in rr])['mean'],source_unique=stats([r[name]['quality']['source_reuse']['unique_count'] for r in rr])['mean'],target_unique=stats([r[name]['quality']['target_reuse']['unique_count'] for r in rr])['mean']))
    write(out/'metrics.json',metrics);csvwrite(out/'metrics.csv',summaryrows);write(out/'spatial_coverage.json',spatial);write(out/'paired_comparisons.json',paired)
    csvwrite(out/'per_pair.csv',pairrows);csvwrite(out/'per_pair_spatial_coverage.csv',coverage_rows);csvwrite(out/'E1_E2_success_groups.csv',group_rows)
    write(out/'audit.json',dict(pairs=len(records),all_passed=True,all_exact_quota=True,history_and_Oracle_exact=True,checks=audit,summary_code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),analysis_revision=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()))
    quality=table(['实验','SR@5px','每对名额均值','Purity micro / macro','Recall全G / S2内','粗误差中位/P90 px'],[[name,pct(metrics[name]['success_rate@5px']),fmt(metrics[name]['quota_distribution']['mean']),pct(metrics[name]['purity_micro'])+' / '+pct(metrics[name]['purity_macro']['mean']),pct(metrics[name]['recall_global_micro'])+' / '+pct(metrics[name]['recall_within_S2_micro']),fmt(metrics[name]['coarse_error_pooled']['median'])+'/'+fmt(metrics[name]['coarse_error_pooled']['p90'])] for name in PATHS])
    coverage_tables=[]
    for subset,label in [('coverage_all','全部选择点'),('coverage_nominal_correct','名义正确点'),('coverage_coarse_GT5','粗连续残差<5px点')]:
        coverage_tables.append('### '+label+'\n\n'+table(['实验','源/目标唯一数均值','源/目标凸包面积均值','源/目标4×4格占用均值','源/目标凸包P10/P90'],[[name,'/'.join(fmt(spatial[name][subset][side]['count']['mean']) for side in ['source','target']),'/'.join(fmt(spatial[name][subset][side]['hull_area_fraction']['mean']) for side in ['source','target']),'/'.join(fmt(spatial[name][subset][side]['grid_4x4_occupied']['mean']) for side in ['source','target']),' ; '.join(fmt(spatial[name][subset][side]['hull_area_fraction']['p10'])+'/'+fmt(spatial[name][subset][side]['hull_area_fraction']['p90']) for side in ['source','target'])] for name in PATHS]))
    reuse=table(['实验','源/目标额外复用槽位','源/目标复用比例','源/目标最大重复次数'],[[name,'/'.join(str(metrics[name]['endpoint_reuse'][side]['reuse_slots_total']) for side in ['source','target']),'/'.join(pct(metrics[name]['endpoint_reuse'][side]['reuse_fraction_micro']) for side in ['source','target']),'/'.join(str(metrics[name]['endpoint_reuse'][side]['max_multiplicity']) for side in ['source','target'])] for name in PATHS])
    pairtable=table(['比较（前减后）','SR5 Δpp [95%父图区间]','Purity Δpp [95%父图区间]','SR5仅前成功/仅后成功'],[[key,f"{v['SR5_pp']['delta']:+.2f} [{v['SR5_pp']['CI95_low']:+.2f},{v['SR5_pp']['CI95_high']:+.2f}]",f"{v['purity_pp']['delta']:+.2f} [{v['purity_pp']['CI95_low']:+.2f},{v['purity_pp']['CI95_high']:+.2f}]",str(v['SR5_cross']['first_only'])+'/'+str(v['SR5_cross']['second_only'])] for key,v in paired.items()])
    (out/'tables.md').write_text(quality+'\n\n'+reuse+'\n\n'+'\n\n'.join(coverage_tables)+'\n\n'+pairtable+'\n')
    report=f'''# Oracle排序、一对一约束与成员质量诊断

完成固定952对E0–E3对照。四组在每个样本上的**实际选择点数完全相同**，K_i取E0实际S4点数，均值{metrics['E0']['quota_distribution']['mean']:.4f}；没有用上限相同代替实际数量相同。E1允许源和目标各自复用，成员边本身不重复；E0/E2/E3均一对一。

{quality}

## 实验与公平性

- E0：原始局部双向选择，所有952对逐成员、分数、精定位坐标/矩阵/内点/SR与旧B零差异。
- E1（GT辅助）：同S2全部有效候选边，按粗成员中心连续真值误差升序、原描述子分数降序、成员/代表ID排序，取前K_i；**源点和目标点都允许重复使用，同一边只出现一次**。
- E2（GT辅助）：同一GT误差排序，贪心源/目标一对一，取满K_i；选边与原Oracle完全相同，精定位点、几何矩阵/内点和81.83%全部精确复现。
- E3（无GT）：原描述子相似度降序、ID排序，贪心一对一，取满K_i；不读取GT，不乘代表概率。

共同范围为B原S2，权重、特征、预处理、原非负/非零过滤、细定位与最终RANSAC/随机种子全部固定。真实成员网格坐标进入原定位头；GT连续目标坐标从不直接输入定位或估计。任一组名额不足则整次实验报错，而非补造边或隐瞒不足；本次952对全部满足精确共同名额，最终有效点数另存逐样本表。

E1/E2比较隔离的是“在GT误差排序下施加端点一对一约束”的效果，约束同时改变所选边、重复权重与空间分布，不能单独归为某一机制。E3/E2在同一对一及同名额下比较排序依据；E3/E0还改变互NN准入/排序过程，不是只改tie-break。两组GT辅助结果都不是可部署性能或理论上界。

## 成员质量定义

所有Purity、Recall、空间覆盖和粗几何误差主指标均在**精定位前**计算。

固定名义G沿用旧协议：光学stride8中心(8x+3.5,8y+3.5)经同一个float32 A_forward映射到augSAR，在[0,255]视野及双方有效coarse mask内，floor((xy+.5)/8)量化成目标成员。原生256，无新增crop/resize/padding。G与所选输出无关；全952 |G|={metrics['E0']['G']}，原S2覆盖的G数={metrics['E0']['covered_G']}。这不是物理稠密真值，也不是SR上界。

令Q为唯一成员边集，Purity=|Q∩G|/|Q|，Recall_global=|Q∩G|/|G|；另报Recall_within_S2=|Q∩G|/|G∩S2|，后者不能当全局召回。重复端点不重复计正确边；分母0记null。micro先汇总计数，macro先逐图计算再平均，二者均提供分布。

粗误差=||A_gt x_u-y_v||，x_u/y_v为实际成员格点，不是精定位点；保存所有连续值、均值/中位/P90和<3/<5通过率，另存名义正确子集。表中误差为池化分位数，逐图中位/P90的分布见metrics.json。最终SR@5则是既有固定可见probe上的变换RMSE严格<5px，不是点级正确率；失败保留952分母。

## 重复匹配与有效空间支持

{reuse}

复用槽位=K_i−该侧唯一端点数；不等于重复边数。所有组重复边数为0。空间覆盖先对该侧端点去重，因此重复源/目标不会虚增覆盖或点数。主覆盖包括凸包面积/[255²]、4×4格占用、bbox跨度和PCA比/近共线，不用匹配数量代替覆盖。

{chr(10).join(coverage_tables)}

全部点的覆盖可能被错误匹配撑大；名义正确点覆盖、连续粗误差<3/<5子集覆盖因此必须同时比较。即使凸包接近，也可能格子占用或内部密度不同，逐对记录和覆盖热图用于补充，不能用一个平均面积断言因果。

## 配对比较与解释边界

{pairtable}

区间按238个已核验512分发父图、每图4patch，配对cluster bootstrap2000次、seed20261125；上层卫星scene相关性仍未知。覆盖均值差的同类区间、E1/E2成功失败交叉分组及覆盖/纯度分布均保存在paired_comparisons.json与E1_E2_success_groups.csv。不能仅凭E1/E2的SR变化证明重复权重或空间覆盖是唯一原因。

E2选出名义正确成员共{metrics['E2']['correct_pairs']}，Purity={pct(metrics['E2']['purity_micro'])}、全G Recall={pct(metrics['E2']['recall_global_micro'])}、S2内Recall={pct(metrics['E2']['recall_within_S2_micro'])}；81.83%是这些成员经原精定位及几何后的配准成功率，不能反推其成员全部正确。选择只依赖GT误差排序，不以G身份或3/5px阈值只留正确成员。

## 交付与版本

运行提交 `{run['provenance']['running_revision']}`，起点917ce60477bf2e1947c33ac66c149a9bd5152d09，分支codex/oracle-ranking-controls-v1。没有训练、语义、生产算法替换或参数搜索。320 passed、1 skipped（新增6项）；所有生产源码SHA及权重/固定清单核验，参数及BN buffer前后无变化。先24门禁再952，未根据结果调规则。

独立日志复核再次计算四组选边、所有精定位前质量/覆盖和最终RANSAC，全部精确一致；E0/E2历史回归零容差，粗残差与定位坐标重算atol1e-10/rtol0。详细命令/坐标定义见REPRODUCE_zh.md，review见REVIEW.md。

- summary/per_pair.csv：每样本每实验名额、正确数、两种Recall、Purity、重复、粗误差及最终SR。
- summary/per_pair_spatial_coverage.csv：全部、名义正确、粗GT3/GT5，源/目标分别的凸包、格子、bbox、PCA。
- summary/metrics.json、spatial_coverage.json：micro、macro、中位/P10/P90及完整重复分布。
- full952/pairs/*.json.gz：原始选边、粗/精坐标、所有粗误差、质量、几何、G与固定S2、来源SHA。

新增5个实现/配置/测试/说明文件：sglm/oracle_ranking_controls.py、scripts/ablate_oracle_ranking.py、tests/test_oracle_ranking_controls.py、configs/oracle_ranking_controls_v1.json、docs/ORACLE_RANKING_CONTROLS_zh.md。其余均为本独立结果目录。结果提交与实际运行提交区分；旧生产及历史结果未改。

本轮完成后停止，不将GT选择视为新方法，不自动改进生产选择器。
'''
    (out.parent/'report.md').write_text(report)
    print(quality);print(reuse)

if __name__=='__main__':main()

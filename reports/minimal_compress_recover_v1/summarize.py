"""Offline-only report; consumes saved predictions, never changes inference."""
import csv,gzip,hashlib,json,math,statistics
from pathlib import Path
from collections import Counter
ROOT=Path(__file__).resolve().parent
PATHS=['A0','A1','B','C']
def load(p):return json.loads((ROOT/p).read_text())
def write(p,v):(ROOT/p).write_text(json.dumps(v,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
def mean(xs):return statistics.mean(xs) if xs else None
def median(xs):return statistics.median(xs) if xs else None
def pct(xs,p):
    xs=sorted(xs);i=(len(xs)-1)*p;a=int(i);b=min(a+1,len(xs)-1)
    return xs[a]+(xs[b]-xs[a])*(i-a) if xs else None
def csvwrite(p,rows):
    with (ROOT/p).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def table(headers,rows):return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |',*['| '+' | '.join(map(str,r))+' |' for r in rows]])
def fmt(x):return '—' if x is None else f'{x:.4f}' if isinstance(x,float) else str(x)
summary=load('full952/summary.json');revision=summary['provenance']['running_revision']
assert len(summary['reproduction'])==952 and all(all(x[k] for k in ['A0_A1_points_IDs_exact','representative_scores_exact','matrices_exact','historical_A0_matrix_exact','B_C_candidate_domains_exact']) for x in summary['reproduction'])
metrics=[];perpair=[];diags={};cases=[];normal_hashes=None;stages=[];timing=[]
for path in PATHS:
    doc=load(f'full952/{path}_pairs.json');rows=doc['pairs'];s=doc['summary']
    assert len(rows)==952 and doc['provenance']['running_revision']==revision
    metrics.append(dict(path=path,SR3_count=sum(r['evaluation']['success']['3'] for r in rows),SR3_pct=s['success_rate@3px']*100,SR5_count=sum(r['evaluation']['success']['5'] for r in rows),SR5_pct=s['success_rate@5px']*100,solved=s['solved_pairs'],failed=s['failed_pairs'],total=952,solved_median_rmse_px=s['solved_median_rmse_px'],solved_p90_rmse_px=s['solved_p90_rmse_px'],mean_matches=s['mean_matches']))
    support=[r['diagnostics']['support_recall'] for r in rows if 'support_recall' in r['diagnostics']]
    denominator=sum(r['denominator'] for r in support);hits=sum(r['support_hits'] for r in support)
    budget={k:sum(r['counts'].get(k,0) for r in rows) for k in ['k_rep_truncated','e_max_truncated','c_max_truncated','p_max_truncated','f_max_truncated','refinement_invalid','negative_or_zero_norm_rejected','duplicate_pairs_removed','source_or_target_conflicts_removed']}
    medians=[r['diagnostics']['final_point_error']['median_px'] for r in rows if r['diagnostics']['final_point_error']['median_px'] is not None]
    before=[r['diagnostics']['coarse_member_or_anchor_point_error']['median_px'] for r in rows if r['diagnostics']['coarse_member_or_anchor_point_error']['median_px'] is not None]
    final_errors=[];coarse_errors=[]
    # Reconstructing offline nominal GT from summary is intentionally avoided;
    # saved per-pair error summaries suffice, macro average explicitly labelled.
    d=dict(mean_representative_slots=[mean([r['counts']['representative_slots'][i] for r in rows]) for i in range(2)],
        mean_valid_representatives=[mean([r['counts']['valid_representatives'][i] for r in rows]) for i in range(2)],
        min_valid_representatives=[min(r['counts']['valid_representatives'][i] for r in rows) for i in range(2)],
        representative_matrix_shapes=sorted({str(r['counts']['representative_correlation_shape']) for r in rows}),
        mean_candidate_domains=mean([r['counts']['support_candidates_admitted'] for r in rows]),
        mean_actual_local_elements=mean([r['counts']['actual_local_correlation_elements'] for r in rows]),
        max_actual_local_elements=max(r['counts']['actual_local_correlation_elements'] for r in rows),
        max_points_entering_refinement=max(r['counts']['enter_refinement'] for r in rows),
        mean_points_entering_refinement=mean([r['counts']['enter_refinement'] for r in rows]),
        budget_and_rejections=budget,
        support_denominator=denominator or None,support_hits=hits if support else None,support_recall_micro=hits/denominator if denominator else None,
        recovered_before=sum(r['recovered_member_hits_before_refinement_validity'] or 0 for r in support) if path in ['A1','B'] else None,
        recovered_after=sum(r['recovered_member_hits_after_refinement_validity'] or 0 for r in support) if path in ['A1','B'] else None,
        missed_coarse_support=sum(r['diagnostics'].get('missed_coarse_support_members',0) for r in rows) if support else None,
        missed_within_support=sum(r['diagnostics'].get('missed_members_within_selected_support') or 0 for r in rows) if path in ['A1','B'] else None,
        mean_per_pair_median_point_error_px=mean(medians),mean_per_pair_median_pre_refine_error_px=mean(before),
        all_matches_weighted_mean_error_px=sum(r['diagnostics']['final_point_error']['count']*(r['diagnostics']['final_point_error']['mean_px'] or 0) for r in rows)/sum(r['diagnostics']['final_point_error']['count'] for r in rows),
        mean_per_pair_p90_point_error_px=mean([r['diagnostics']['final_point_error']['p90_px'] for r in rows if r['diagnostics']['final_point_error']['p90_px'] is not None]),
        mean_source_hull_fraction=mean([r['diagnostics']['source_coverage']['hull_area_fraction'] for r in rows]),
        mean_target_hull_fraction=mean([r['diagnostics']['target_coverage']['hull_area_fraction'] for r in rows]),
        mean_source_occupied_4x4=mean([r['diagnostics']['source_coverage']['grid_4x4_occupied'] for r in rows]),
        source_near_collinear_pairs=sum(r['diagnostics']['source_coverage']['near_collinear'] for r in rows),
        geometry_status_counts=dict(Counter(r['estimation']['status'] for r in rows)),
        zero_mean_fallbacks=sum(sum(r['counts'].get('zero_mean_fallbacks',[])) for r in rows),
        all_zero_groups=sum(sum(r['counts'].get('all_zero_groups',[])) for r in rows))
    diags[path]=d
    for r in rows:
        b=r['image_bindings'];c=r['counts'];dr=r['diagnostics'];ev=r['evaluation'];sr=dr.get('support_recall',{})
        assert b[0]['modality']=='optical' and b[1]['modality']=='sar' and b[0]['sample_ids']==b[1]['sample_ids']==[r['pair_id']]
        assert b[0]['input_sha256'] and b[1]['input_sha256'] and b[0]['preprocessing_id']==b[1]['preprocessing_id']
        for side,key in enumerate(['source_member_ids','target_member_ids']):
            ids=r['matches'][key]
            if path!='C':assert all(0<=i<1024 for i in ids) and len(set(ids))==len(ids)
        if path in ['A1','B']:
            assert c['actual_local_correlation_elements']==c['admitted_member_comparisons']<=16384
            assert c['enter_refinement']<=1024 and c['support_candidates_admitted']<=1024
        perpair.append(dict(path=path,index=r['index'],pair_id=r['pair_id'],status=r['estimation']['status'],solved=ev['solved'],rmse_px=ev['rmse_px'],SR3=ev['success']['3'],SR5=ev['success']['5'],matches=c['final_pairs'],inliers=r['estimation']['inliers'],support_domains=c['support_candidates_admitted'],local_elements=c['actual_local_correlation_elements'],enter_refinement=c['enter_refinement'],support_denominator=sr.get('denominator'),support_hits=sr.get('support_hits'),recovered_before=sr.get('recovered_member_hits_before_refinement_validity'),recovered_after=sr.get('recovered_member_hits_after_refinement_validity'),point_error_median_px=dr['final_point_error']['median_px'],pre_refine_error_median_px=dr['coarse_member_or_anchor_point_error']['median_px'],source_hull=dr['source_coverage']['hull_area_fraction'],optical_sha256=b[0]['input_sha256'][0],sar_sha256=b[1]['input_sha256'][0],preprocessing_id=b[0]['preprocessing_id']))
    if path=='B':
        for kind,key in [('粗支持漏召回','missed_coarse_support_members'),('支持域内成员未保留','missed_members_within_selected_support')]:
            for r in sorted(rows,key=lambda x:x['diagnostics'][key],reverse=True)[:3]:cases.append(dict(category=kind,pair_id=r['pair_id'],count=r['diagnostics'][key],rmse_px=r['evaluation']['rmse_px']))
    for r in rows:
        if not r['evaluation']['solved']:cases.append(dict(category=path+'几何失败',pair_id=r['pair_id'],status=r['estimation']['status']))
    for mode in ['normal','strict']:
        bench=load(f'benchmark_{path}_{mode}/timing.json');bs=bench['summary']
        assert bench['provenance']['running_revision']==revision and all(r['stage_call_matches_primary_output_exact'] for r in bench['profiles'])
        assert bs['measurements']==120 and bs['pairs']==24
        if normal_hashes is None:normal_hashes=bs['input_hashes']
        assert normal_hashes==bs['input_hashes']
        timing.append(dict(path=path,mode=mode,median_ms=bs['median_ms'],p90_ms=bs['p90_ms'],peak_allocated_MiB=bs['peak_allocated_MiB'],peak_reserved_MiB=bs['peak_reserved_MiB']))
        keys=sorted(set().union(*(r['stage_ms'] for r in bench['profiles'])))
        for key in keys:
            vals=[r['stage_ms'][key] for r in bench['profiles'] if key in r['stage_ms']]
            stages.append(dict(path=path,mode=mode,stage=key,n=len(vals),median_ms=median(vals),p90_ms=pct(vals,.9)))
    del doc,rows
csvwrite('metrics.csv',metrics);csvwrite('per_pair.csv',perpair);csvwrite('latency.csv',timing);csvwrite('stages.csv',stages);write('diagnostics.json',diags);write('failure_cases.json',cases)
write('delivery_audit.json',dict(running_revision=revision,full_pairs=952,A0_A1_exact=True,A0_history_exact=True,B_C_candidates_exact=True,all_path_mode_timing_inputs_equal=True,all_profiles_equal_primary=True,member_ids_in_range_unique=True,input_bindings_valid=True,budgets_satisfied=True,normal_strict_check24=load('normal_strict_regression.json'),test_result='295 passed, 1 skipped; 16 new tests'))
quality=table(['路径','SR@3px','SR@5px','求解/失败/总数','RMSE中位/P90 px','平均点数'],[[r['path']+('（不完整）' if r['path']=='C' else ''),f"{r['SR3_pct']:.2f}% ({r['SR3_count']}/952)",f"{r['SR5_pct']:.2f}% ({r['SR5_count']}/952)",f"{r['solved']}/{r['failed']}/952",f"{r['solved_median_rmse_px']:.4f}/{r['solved_p90_rmse_px']:.4f}",f"{r['mean_matches']:.2f}"] for r in metrics])
efficiency=table(['路径','检查','中位 ms','P90 ms','峰值 allocated MiB','峰值 reserved MiB'],[[r['path'],r['mode'],*(f"{r[k]:.3f}" for k in ['median_ms','p90_ms','peak_allocated_MiB','peak_reserved_MiB'])] for r in timing])
point_errors=table(['路径','所有点加权均值 px','逐对P90的均值 px'],[[p,fmt(diags[p]['all_matches_weighted_mean_error_px']),fmt(diags[p]['mean_per_pair_p90_point_error_px'])] for p in PATHS])
diagnostic=table(['路径','平均有效代表 O/S','候选域/对','局部元素/对','支持覆盖','恢复后命中/分母','点误差前/后 px','源凸包面积'],[[p,'/'.join(f'{x:.1f}' for x in diags[p]['mean_valid_representatives']),fmt(diags[p]['mean_candidate_domains']),fmt(diags[p]['mean_actual_local_elements']),fmt(diags[p]['support_recall_micro']),('—' if diags[p]['recovered_after'] is None else f"{diags[p]['recovered_after']}/{diags[p]['support_denominator']}"),f"{fmt(diags[p]['mean_per_pair_median_pre_refine_error_px'])}/{fmt(diags[p]['mean_per_pair_median_point_error_px'])}",fmt(diags[p]['mean_source_hull_fraction'])] for p in PATHS])
notes=[]
for p in ['A1','B']:
    d=diags[p];notes.append(f"- {p}：投影有效原成员分母 {d['support_denominator']}；候选支持命中 {d['support_hits']}；粗候选漏召回 {d['missed_coarse_support']}；域内未恢复 {d['missed_within_support']}；恢复前/后命中 {d['recovered_before']}/{d['recovered_after']}；精化拒绝 {d['budget_and_rejections']['refinement_invalid']} 点。")
case_table=table(['类别','样本','计数或状态','RMSE px'],[[c['category'],c['pair_id'],c.get('count',c.get('status')),fmt(c.get('rmse_px'))] for c in cases])
normal={r['path']:r for r in timing if r['mode']=='normal'}
report=f'''# 无语义压缩—恢复最小基座验收

已完成冻结端到端链路、A0/A1零差异回归、952对固定验证及两种检查模式的完整计时。B的精度低于A1，当前实现也没有端到端加速；减少的相关矩阵和峰值显存不能抵消恢复/索引/检查成本。本轮只交付可复用研究基座，停止等待code review。

## 版本与边界

实际起点 `ebd1a47899aceb103228dca067fdd1053b8638d1`，位于要求的v2 `3a950243ace39094b974302693f55442ed1e3c90` 与契约修复 `c4dca1c5ce505a3e764a296e73b2930424233a37` 之后。分支 `codex/minimal-compress-recover-v1`。所有本报告正式结果实际运行提交 `{revision}`，配置 `config.json`；后续结果交付提交不能冒称运行版本。此前preflight及d6d973c的原子累加版本均不作为正式数据：C的profile回归发现浮点scatter_add顺序导致微小非逐位差异，已改成每桶固定4成员求和；旧输出保留在zzvr runs/minimal_compress_recover_v1/unpublished_scatter_attempt，本报告全部重跑于修复提交。

只增加8个代码/配置/文档/测试文件，旧骨干、v1/v2、定位器、训练保护、RANSAC及历史结果均未修改；运行时校验保护文件SHA。无语义、无训练、无新增网络、无超参数搜索。

## 数据流与质量

图像→原冻结特征→identity/2×2桶→原代表关联→稳定预算→支持域原成员点积互NN→原冻结LocalCorrelation→原过滤/全仿射RANSAC。B使用256槽位、≤4成员，保留1024原始描述子及细特征缓存；C与B候选相同但只有锚点，明确是不完整系统。接口、坐标、窗口、打分及运行命令见 [运行说明](REPRODUCE_zh.md)。

{quality}

SR@t = 全952对中，成功求解且固定16×16可见probe上的 sqrt(mean(||T(x)-GT(x)||²)) 严格小于t的比例。模型输出点不用于选probe。RMSE分位数只含求解成功样本，包括超过成功阈值者；所有失败仍计入SR分母。A0/A1/B都是952求解、0失败，C为951求解、1失败。

952对上A0/A1源/目标坐标、成员ID、原代表概率、几何矩阵/内点逐项零容差一致，A0亦与历史矩阵及指标逐样本一致。A1几何score字段采用成员原始点积，A0使用原代表概率；不声称这两个score相同。normal/strict的24对全部四路径原始结果及汇总零容差一致。

## 完整效率

{efficiency}

strict为调试模式，逐行CSR枚举及主机同步开销很高，不能用strict的A1/B差异声称生产加速；A0保留原行为无额外CSR。

RTX5090 GPU4，Torch2.11+cu128，BF16 autocast、batch1、Torch线程4、seed20261125。24固定对，每对预热3、测5，120记录/路径/模式，8个独立单模型进程，独占GPU检查，全调用前后CUDA同步。CPU uint8→归一化/输入hash/H2D→现场特征→CSR及索引→关联→成员恢复→共同精化→D2H/过滤/RANSAC；不含模型加载、磁盘读取、合成warp或GT。没有预缓存原始特征。峰值allocated包含常驻权重/缓存/工作空间，reserved单列。

normal下B相对A1中位耗时增加 {(normal['B']['median_ms']/normal['A1']['median_ms']-1)*100:.1f}%，峰值allocated减少 {(1-normal['B']['peak_allocated_MiB']/normal['A1']['peak_allocated_MiB'])*100:.1f}%。相对原A0亦不加速。B代表相关元素从1,048,576变65,536（16倍减少）仅是计算规模变化，不能写成实际加速。

阶段明细表见 [stages.csv](stages.csv)，主计时逐次记录见各benchmark目录。阶段为另外一次同步profile（24次），输出与主调用零容差一致，不能相加各阶段中位数作为总时间。前向身份复核/冻结检查及部分输出诊断未单列阶段，仍包含在主端到端时延；阶段分解非穷尽。表示子阶段嵌套于总构造；support_read_and_member_correlation包含局部互NN，member_pair_selection_and_budget是合并后的排序/冲突/P/F；总恢复阶段包含这两部分。A0只有profile用相同全预算UniformB0辅助函数拆解，主计时仍原predict。A0没有新增CSR，不人为增加检查。

## 失败与中间诊断

{diagnostic}

{point_errors}

点误差是每对所有输出预测的中位误差再作跨样本平均；精化前/后使用同一最终有效点集合。不是内点误差，也不是上表probe RMSE。所有点加权均值对每个输出点同权；逐对P90均值不是池化P90。源凸包为图像面积归一化。支持覆盖按原始有效光学网格中心经名义仿射落入有效SAR格子统计；这是合成协议下的网格诊断，不是物理稠密真值召回。A1/B/C共同分母固定。

{chr(10).join(notes)}

B的候选支持覆盖12.25%高于A1的8.46%，但2×2域比单成员域更宽；最终精确成员命中反而更低，不能把域覆盖上升解释为定位质量提升。

这些计数是对“可投影原成员”的诊断，不是互斥的样本失败分类，也不能据此证明压缩分布失配的单一因果。预算k/E/C/P/F截断在本次A1/B全量均为0；未通过提高预算或调整阈值改善结果。人工预算测试实际触发并验证截断。几何退化在正式样本未出现，空/无效/退化情况由新旧测试覆盖。

{case_table}

B比C恢复出更多有效位置，说明恢复链路有用；B仍显著弱于A1，当前结果只表明这个固定分桶及冻结关联设置损失了质量。候选一对一、压缩描述子分布和有限支持域都是可能限制，不将失败解释为语义方法无效。

## 正确性与保护

完整测试295 passed、1 skipped；新增16项，见 [测试日志](tests.txt)。覆盖identity引用与旧路径、有效成员唯一覆盖、batch局部CSR、空/部分无效/非整除/双侧不同网格、内容修改对关联/恢复的因果、锚点不冒充成员、错误支持不全图重搜、稳定并列/零范数、重复冲突/预算、原始1024²相关禁用、冻结参数无更新、旧训练/定位保护。新增坐标裁剪/缩放/padding往返容差1e-5；归一化例atol1e-7/rtol0；精化范围允许1e-6浮点边界；其他ID/CSR/冻结state/回归是精确相等。跳过项为环境缺少transformers的旧teacher测试模块，未下载重型模型。

逐样本输出复核成员ID范围及唯一性、身份/模态/实际输入hash、预算和实际局部计算数相等，详见 [delivery_audit.json](delivery_audit.json)，代码行导航见 [REVIEW.md](REVIEW.md)。CSR严格检查、成员≤4及无跨batch由测试与strict24验证；全952使用normal认证路径，未另对952重复逐行strict枚举。normal模式仍有主机同步和CPU稳定排序，不是性能优化终版。F上限含义为一次批量精化中的点数，另记refinement_calls。

## 文件与复现

新增实现文件：`sglm/m1/minimal_bucket.py`、`sglm/m1/recovery.py`、`sglm/m1/minimal_pipeline.py`；运行器 `scripts/minimal_compress_recover.py`；独立配置 `configs/minimal_compress_recover_v1.json`；测试 `tests/test_minimal_compress_recover.py`；审计与接口文档 `docs/MINIMAL_COMPRESS_RECOVER_AUDIT_zh.md`、`docs/MINIMAL_COMPRESS_RECOVER_zh.md`。结果只在新目录。

[metrics.csv](metrics.csv)保存精度；[per_pair.csv](per_pair.csv)保存3808行逐样本指标、计数、hash与诊断；[diagnostics.json](diagnostics.json)保存覆盖、拒配及预算汇总。各full952/*_pairs.json.gz保留完整点对/分数/估计矩阵/内点、身份、来源版本（解压与原JSON字节一致）；原JSON留在zzvr，压缩件纳入结果交付以避免GitHub单文件大小限制。无图像、权重或数据集副本。配置保存数据划分与checkpoint SHA，版本记录见 [version.json](version.json)。

文件推理CLI另做了无GT读取烟囱测试，点对、估计、计数及身份与对应验证样本零差异，见 predict_smoke/check.json。

同一环境按REPRODUCE命令可直接测试、推理、check24、evaluate、benchmark；输出目录必须新建。没有训练命令，train(True)/matching_loss和旧非identity路径均明确拒绝。

## 限制与停止

原生256、batch1推理；其他网格仅模块测试；未验证跨设备/多轮计时；未开发学习型压缩监督；未接入语义及新补偿机制。代表相关减少和显存减少均不能写成SR提升或端到端加速。最小链路验收完成，B未达到质量/速度优势；停止等待code review，不进入语义、模块二或压缩匹配训练。
'''
(ROOT/'report.md').write_text(report)
print(quality);print(efficiency)

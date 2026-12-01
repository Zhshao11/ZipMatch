"""Evidence-led report from immutable domain/tie/edge diagnostics."""
from pathlib import Path
import json,csv
R=Path(__file__).resolve().parent
j=lambda p:json.loads((R/p).read_text())
def fmt(v):return '—' if v is None else f'{v:.4f}' if isinstance(v,float) else str(v)
def pct(v):return '—' if v is None else f'{100*v:.2f}%'
def table(h,rows):return '\n'.join(['| '+' | '.join(h)+' |','| '+' | '.join(['---']*len(h))+' |',*['| '+' | '.join(map(str,r))+' |' for r in rows]])
PATHS=['B','D','G','D_keep','G_keep']
m=j('summary/metrics.json');ties=j('summary/tie_summary.json');paired=j('summary/paired_comparisons.json');within=j('summary/within_domain_score_evidence.json');alloc=j('summary/allocation_summary.json');replacement=j('summary/replacement_summary.json');run=j('full952/run_summary.json');cases=j('summary/cases.json')
main=table(['方法','SR@3 / SR@5','GT5点均值','入口/输出均值','GT3正确源/目标凸包','RMSE中位/P90 px','原总评分均值','与B重合均值'],[[name,pct(m[name]['success_rate@3px'])+' / '+pct(m[name]['success_rate@5px']),fmt(m[name]['per_pair_stats']['correct5']['mean']),fmt(m[name]['per_pair_stats']['K']['mean'])+'/'+fmt(m[name]['per_pair_stats']['post_points']['mean']),fmt(m[name]['per_pair_stats']['GT3_source_hull']['mean'])+'/'+fmt(m[name]['per_pair_stats']['GT3_target_hull']['mean']),fmt(m[name]['solved_median_rmse_px'])+'/'+fmt(m[name]['solved_p90_rmse_px']),fmt(m[name]['per_pair_stats']['objective']['mean']),fmt(m[name]['per_pair_stats']['B_overlap']['mean'])] for name in PATHS])
paired_table=table(['比较（前减后）','SR5 Δpp [父图95%区间]','实际GT5点均值差 [区间]','GT3正确源凸包差 [区间]'],[[key,*[f"{d[k]['delta']:+.3f} [{d[k]['CI95_low']:+.3f},{d[k]['CI95_high']:+.3f}]" for k in ['SR5','correct5','GT3_source_hull']]] for key,d in paired.items()])
cover=table(['方法','全部源/目标占用格均值','GT5正确源/目标占用格均值','正确源/目标HHI均值','有输出域数均值','有GT5正确点域数均值'],[[name,fmt(m[name]['all_source_occupied']['mean'])+'/'+fmt(m[name]['all_target_occupied']['mean']),fmt(m[name]['correct_source_occupied']['mean'])+'/'+fmt(m[name]['correct_target_occupied']['mean']),fmt(m[name]['correct_source_HHI']['mean'])+'/'+fmt(m[name]['correct_target_HHI']['mean']),fmt(alloc['active_domains'][name]['mean']),fmt(alloc['correct_domains'][name]['mean'])] for name in PATHS])
repltable=table(['转变','集合','边数','原score均值（按边）','粗残差均值 px','实际精化后GT5数','精化后残差均值 px'],[[transition,category,v['edges'],fmt(v['score_mean_edge_weighted']),fmt(v['coarse_mean_edge_weighted']),v['post_GT5_existing'],fmt(v['post_residual_mean_edge_weighted'])] for transition,x in replacement.items() for category,v in x.items()])
alloc_table=table(['G相对B域名额','域数','域score均值（逐对均值再平均）','B/G点数','B/G实际GT5数'],[[key,v['domains'],fmt(v['per_pair_score_mean']['mean']),str(v['B_points'])+'/'+str(v['G_points']),str(v['B_GT5'])+'/'+str(v['G_GT5'])] for key,v in alloc['strata'].items()])
strict_table=table(['替换审计','有新增错点及删除好点的域','严格高分错误边域','涉及图像对','严格高分/并列/低分比较数'],[[key,v['eligible_domains'],v['domains_with_strict_wrong_higher'],v['pairs_with_strict_wrong_higher'],str(v['strict_wrong_higher'])+'/'+str(v['equal_wrong'])+'/'+str(v['lower_wrong'])] for key,v in within['actual_refined_replacement_preferences'].items()])
validity_table=table(['方法','求解成功/失败','后端无效删除总数','几何非有限/负分过滤总数','不可评价GT投影点总数','可评价GT5均值'],[[name,f"{m[name]['solved_pairs']}/{m[name]['failed_pairs']}",int(m[name]['per_pair_stats']['post_invalid']['mean']*952),int(m[name]['per_pair_stats']['score_filtered']['mean']*952),int(round(m[name]['per_pair_stats']['GT_projection_invalid']['mean']*952)),fmt(m[name]['per_pair_stats']['GT5_evaluable']['mean'])] for name in PATHS])
pairs_by_method={}
for row in csv.DictReader((R/'summary/per_pair_main.csv').open()):pairs_by_method.setdefault(row['path'],{})[row['index']]=row
signrows=[]
for first,second in [('D','B'),('G','B'),('G','D'),('D_keep','D'),('G_keep','G')]:
 for metric in ['correct5','GT3_source_hull','GT3_target_hull']:
  delta=[float(row[metric])-float(pairs_by_method[second][i][metric]) for i,row in pairs_by_method[first].items()]
  signrows.append([first+'−'+second,metric,sum(v>0 for v in delta),sum(v==0 for v in delta),sum(v<0 for v in delta)])
signtable=table(['比较','逐对指标','提高对数','不变对数','下降对数'],signrows)
khist=table(['方法','k=0域数','k=1','k=2','k=3','k=4'],[[name,*[alloc['domain_cardinality_hist'][name].get(str(k),0) for k in range(5)]] for name in PATHS])
# Use real paired outcomes, including failures and improvement cases.
cross=list(csv.DictReader((R/'summary/success_cross_tables.csv').open()))
cross_table=table(['比较','阈值','双方成功','仅前成功','仅后成功','双方失败'],[[key,t,*[next(int(r['pairs']) for r in cross if r['comparison']==key and int(r['threshold'])==t and int(r['first_success'])==a and int(r['second_success'])==b) for a,b in [(1,1),(1,0),(0,1),(0,0)]]] for key in paired for t in [3,5]])
report=f'''# 成员评分机制诊断：域内、跨域与并列

本轮完成同一952对、冻结原评分和后端的B/D/G与keep对照。**优先研究跨域名额分配及评分可比性的受控约束**：D保持每域原B数量后，质量明显接近B；G跨域重分配后出现更大额外下降，伴随正确点及空间支持损失。域内严格错误偏好也有直接替换证据；keep未恢复G主要退化，不能把问题归为任意BF16并列选择。这个结论不是校准失效的因果证明，也不保证某种分数校准或覆盖规则有效。

## 统一对照

- B：原生产局部双向选择，逐对K及每域k_ab来自既有精定位入口。
- D：固定每个原支持域对k_ab，最大化同原始score总和，双侧一对一。
- G：已有精确全局固定K，允许跨域重分配。
- D_keep/G_keep：仅在对应主目标精确最优集合中最大化与B成员边重合；主目标完全相同，仍并列时原稳定成员ID。

{main}

{paired_table}

D−B的SR@5差为−1.8908pp，95%区间[−3.9916,+0.2101]包含0；实际GT5点均值差−0.1092的区间也包含0，不能宣称域内总体SR或正确点数已稳定退化；GT3正确点凸包覆盖则有小幅下降，双侧差值区间均低于0。G−D为−15.3361pp，[−18.0672,−12.6050]不含0，实际GT5点均值差−4.6796。当前证据优先级来自这些配对对照、替换质量与覆盖的联合观察，而非只看单次SR。

当前无语义B采用2×2特征位置分区，每侧支持域最多4成员，成员评分矩阵最多4×4；这是成员矩阵尺寸，不能混同于更早语义模块的(4,4)空间单元契约。原成员score是已归一化原描述子的直接点积，来自原torch.bmm在本轮BF16 autocast下的实际结果；未乘代表概率、未做softmax或重标定。

SR@t的准确判定：原固定16×16网格中心探针经GT及双侧有效mask筛选后，计算估计仿射与GT的前向位置误差RMSE；严格RMSE<t px记成功。分母始终为全部952对，求解/评价失败记不成功。点级GT5是实际精定位匹配残差<5 px，与样本级SR@5不同。

对照全部满足精确G=G_keep≥D=D_keep≥B，原float以无损二进制有理数整数表示核验，容差0；没有epsilon、归一化、改评分或GT选解。D/D_keep每域原数量和所有方法总K精确不变。域间成员端点共享为0，每条成员边只有唯一支持域/association；若共享实现会显式阻塞，不独立求解后去重。

这里B→D与D→G只能作受控比较，不能把SR差相加后称为两种机制的百分比贡献。区间按238个已核验512分发父图、每图4patch，配对cluster bootstrap2000次、seed20261125；未知上层卫星scene相关性仍在。952清单是多轮使用的开发评价材料，不称独立新测试集。

## 域内分数与替换边

{repltable}

新增/删除边作为集合分别统计，不任意一一配对。按图像对、支持域与按边汇总均交付；上表共有边用转变后方法的实际后端标签，删除边用转变前，新增边用转变后；每条实际精化输出均可追溯。它们的质量差可以来自匹配约束耦合，不能把所有新增边都说成逐条严格高分。

全候选的**粗残差**诊断：包含可评价粗GT5好/坏边的域共{within['coarse_good_bad_domains']}；其中{within['domains_with_wrong_strict_higher']}个域存在粗错误边严格高于粗正确边，同行/同列竞争分别为{within['domains_with_same_row_wrong_strict_higher']}/{within['domains_with_same_column_wrong_strict_higher']}个域。这是全候选排序线索，不是用粗点冒充精定位后GT5。比较数、逐对分布与候选可评价范围保存在within_domain_score_evidence.json与per_domain.csv。

下面只使用**实际被相应方法选中、经过原精定位、GT投影可评价**的新增错点与删除好点，在同域内比较原score；做集合内全部比较，而非人为配边：

{strict_table}

B→D_keep仍出现严格高分错误边替换正确边，才构成排除纯canonical并列选择后的域内失配直接证据。即便这些局部现象存在，D的总体正确点/覆盖/SR变化也必须联合看；不能只凭候选逆序比例决定主因。

逐对改善/下降计数如下，候选多的图像对不会因此获得更高权重；更完整分布在逐对表中。这些方向计数描述受控结果，不单独证明因果：

{signtable}

## BF16并列不等于整个匹配目标并列

- 全部候选边{ties['edges']}，域内“重复score多余边数”{ties['repeated_score_excess']}，比例{pct(ties['repeated_score_excess']/ties['edges'])}；落在重复score组中的边数{ties['edges_in_tied_score_groups']}（另一分母定义）。
- 行最大值并列{ties['row_max_ties']}/{ties['rows']}（{pct(ties['row_max_ties']/ties['rows'])}）；列最大值并列{ties['column_max_ties']}/{ties['columns']}（{pct(ties['column_max_ties']/ties['columns'])}）。原argmax用更小成员ID，另报strict竞争rank和stable rank。
- 各域所有可行基数前沿共{ties['domain_cardinality_frontiers']}项，主最优多解{ties['multiple_optimum_frontiers']}项；包括唯一k=0空解，不能把这个比例当作固定原k的多解率。
- 原B在固定k_ab下已为主最优的域{ties['B_optimal_fixed_k_domains']}，D严格提升域{ties['D_strict_improve_domains']}，保持主目标域{ties['D_same_objective_domains']}。
- D存在不同主最优集合的图像对{ties['D_multiple_optima_pairs']}/952；G为{ties['G_multiple_optima_pairs']}/952。局部最优解数量精确枚举，G只记1或≥2，不导出指数规模集合。
- D_keep增加与B重合的样本{ties['D_keep_increased_B_overlap_pairs']}，G_keep为{ties['G_keep_increased_B_overlap_pairs']}。主目标相等已经精确核验，最终指标见主表/配对表。

keep控制的结果应直接按配对SR及正确点变化解释：并列可以影响个别集合和样本，但没有恢复G接近B的总体质量，不能将G下降主要归为任意同分选择。主目标总值提高也不意味着每条替换边严格被偏好；原score差、严格/相等比较与保持主目标的域分别保留。

## 跨域名额与空间支撑

{alloc_table}

{khist}

原域中所有V_ab(k)及边际值以精确分子/共同分母保存，只有逐样本确认域端点独立后才把这些边际解释为全局DP的名额分配依据。G得/失名额域的score和正确点变化按逐域及逐对保存；域均值分数与名额增减的逐图相关分布见domain_score_correlations.csv。分数偏高与获得名额相关，**不能单独证明跨域校准失效**；需要D对照、实际替换质量和覆盖共同支持。

{cover}

占用沿用4×4图像网格，HHI=各格点比例平方和，越高越集中；归一化熵、最大格比例、16格直方图均存原始日志。无正确点时熵/HHI=null，不自动填0。域对有输出/有正确点的数量和图像占用、凸包不是同一指标，不互相替代。主表的GT3凸包与这里GT5正确点占用使用不同阈值，均标明；GT5凸包也在per_pair_spatial_coverage.csv中。

D接近B而G退化，支持“跨域重分配是当前主要额外风险”的判断；但域内逆序、keep的样本级波动及几何空间构型会交互。没有做新的校准方法实验，不能提前指定一种校准、归一化或覆盖约束一定能修复。

## GT与标签有效性

残差方向：光学x经dataset返回float32 A_forward投影到augSAR，与候选粗中心或实际精化目标y比较的欧氏距离，单位px。原生256坐标、stride8中心3.5，无新增resize/crop/padding。名义成员真值集合G_nominal与连续残差分开；真值从不进入D/keep/G选择器。

全候选边的post_by_method只有被相应方法选中并有实际后端输出时才存在，其他null；候选排序仅用明确命名的coarse_GT5_diagnostic。实际选中边的GT5使用原共同后端的真实输出；不同方法共享边的标签不一致数为{within['refined_label_disagreement_on_same_edge_across_methods']}，如不一致将逐方法保留，不强行统一。

既有协议GT5是“全部预测连续残差<5”，为了与历史B/G可比保留该计数；同时明确标记GT_outside_FOV、GT_target_coarse_region_invalid、非有限及可评价状态，GT5_evaluable对不可评价点为null，另报有效范围内正确数，不能自动视为正确，也不把它们静默删除出SR分母。

{validity_table}

无缺失真值样本（冻结清单具备名义合成变换）；可评价GT状态按原目标有效coarse区域判定，未另创物理GT。保留原残差口径与可评价口径的双表，不混用分母。所有失败留在SR分母；几何RMSE中位/P90仅包括求解成功样本，成功求解不等于SR成功。

## 逐对成功/失败关系

{cross_table}

逐对指标、替换集合均有父图ID；按边micro与先逐对macro的统计分别命名，避免大候选样本主导结论。domain_frontiers.csv保留每个基数的主最优唯一性、最大重合及边际；candidate_edge_ranking.csv.gz保留每条候选score、原域、双侧坐标、行列rank/竞争差和GT状态；replacement_edges.csv.gz保存逐边转变与真实精定位标签，未匹配新增/删除的任意配对。

## 结论、优先级与推翻条件

已有直接证据：D/G/keep的精确约束与目标次序成立；固定逐域数量改变域内选边的后果可由B→D直接观察；在同主最优值内最大保留B并未恢复G的主要质量；G域间名额改变伴随正确点和空间支撑变化。实际替换中的严格评分偏好与并列分别统计，不能合并归因。

仍是解释假设：跨域分数不可比的具体来源、域内描述子判别不足的来源，以及几何空间构型与错误点结构如何共同导致最终SR变化。本轮相关统计不是评分校准失效的严格因果证明，也没有证明任何新方法有效。

下一轮建议先在固定原评分、固定候选、固定总K下，以D式逐域名额作为受控锚点研究跨域分配/评分可比性，优先防止把名额从有用空间支持转走；域内严格逆序作为并行判别问题保留。不得仅因D/G的SR差大就宣布唯一原因。若一个不使用GT的跨域控制不能改善实际正确点和覆盖，或独立开发材料上D同样明显退化且D_keep仍显示大量严格域内错误替换，则应转向域内判别优先；若keep在新数据上稳定恢复主要退化，则改为并列及稳定性优先。所有方案需在独立开发选择中预先定义，本轮不自动实施。

## 版本、复现和限制

实际起点6a89169f6b2710a15bca858a7e50f030bade1767，运行提交 `{run['provenance']['running_revision']}`，分支codex/member-score-diagnosis-v1；生产与旧G文件未改。B/G缓存实际运行提交为1ea445604c5467bc72c5a7d90b7327942c936008，逐对缓存SHA、原始E/score、配置、checkpoint/清单/源码全核验；B现场再跑取细特征并核对缓存，24对另做诊断开/关零差异。D与keep精定位/最终几何参数和原输出排序完全相同。

347 passed、1 skipped（新增14项）；包括域内严格高分错误、域内可用但跨域集中、二者共同、空/负/并列、同主目标不同集合、keep不改主目标、共享成员阻塞、各基数暴力交叉、GT改变不改选择、集合重构和Python -O显式异常。skip为既有缺transformers教师模块，未下载网络。关键审计全部显式异常，失败写pair ID/stage阻塞。

固定24门禁后完整952，记录耗时约{run['diagnostic_wall_seconds']:.2f}s，仅诊断墙钟，不与历史normal延迟比较。没有生产测速、新评分、训练、精度切换或调参。父图统计是分发512内容来源，上级scene来源不充分仍如实保留限制。所有候选域独立的结论仅适用于这条冻结S2，遇共享实现显式拒绝。

[REPRODUCE_zh.md](REPRODUCE_zh.md)与[REVIEW.md](REVIEW.md)给出命令、修改文件和审查导航。原始日志按pair容纳G/D/keep所有成员及GT状态；独立统计器重算精确选解、rank、集合差与全部原RANSAC，不加载网络。结果只在本独立目录，实际运行版本与后续结果提交分开。

![评分、名额分配与配准质量](mechanism_summary.png)

## 代表案例

按声明条件取最小index：典型退化、改善、keep导致SR变化（若无则展示集合变化）、B/D/G几何误差差异<0.5px且SR状态相同的无明显变化；不只展示支持结论的样本。

'''
for c in cases:report+=f"![{c['label']}: {c['pair_id']}](case_{c['label']}_{c['index']:04d}.png)\n\n"
report+='本轮完成后停止，等待code review；不自动修改默认生产B、评分或训练路线。\n'
(R/'report.md').write_text(report)
print('Wrote member-score report')

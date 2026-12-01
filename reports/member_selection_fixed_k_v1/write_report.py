"""Evidence-led report generation from immutable fixed-K results."""
from pathlib import Path
import json,csv
R=Path(__file__).resolve().parent
j=lambda p:json.loads((R/p).read_text())
def fmt(x):return '—' if x is None else f'{x:.4f}' if isinstance(x,float) else str(x)
def pct(x):return f'{x*100:.2f}%'
def table(h,rows):return '\n'.join(['| '+' | '.join(h)+' |','| '+' | '.join(['---']*len(h))+' |',*['| '+' | '.join(map(str,r))+' |' for r in rows]])
m=j('summary/metrics.json');c=j('summary/constraint_summary.json');paired=j('summary/paired.json');cost=j('summary/costs.json');shared=j('summary/shared_pair_refinement.json');run=j('full952/run_summary.json');B=m['normal_B'];F=m['fixed_K'];stage=cost['fixed_K']['separate_stage_stats']
quality=table(['方法','SR@3 / SR@5','估计成功/失败/总数','RMSE中位/P90 px','精定位入口/输出均值'],[[name,pct(m[name]['success_rate@3px'])+' / '+pct(m[name]['success_rate@5px']),f"{m[name]['solved_pairs']}/{m[name]['failed_pairs']}/952",fmt(m[name]['solved_median_rmse_px'])+'/'+fmt(m[name]['solved_p90_rmse_px']),fmt(m[name]['per_pair_stats']['pre_points']['mean'])+'/'+fmt(m[name]['per_pair_stats']['post_points']['mean'])] for name in ['normal_B','fixed_K']])
correspondence=table(['方法','粗点GT3/GT5正确数均值','精化后GT3/GT5正确数均值','精化后GT3/GT5错误数均值','精化后GT3/GT5正确比例macro','GT3正确点源/目标凸包均值'],[[name,*[fmt(m[name]['per_pair_stats'][a]['mean'])+'/'+fmt(m[name]['per_pair_stats'][b]['mean']) for a,b in [('pre_correct3','pre_correct5'),('post_correct3','post_correct5'),('post_wrong3','post_wrong5')]],pct(m[name]['per_pair_stats']['post_purity3']['mean'])+'/'+pct(m[name]['per_pair_stats']['post_purity5']['mean']),fmt(m[name]['per_pair_stats']['post_GT3_source_hull']['mean'])+'/'+fmt(m[name]['per_pair_stats']['post_GT3_target_hull']['mean'])] for name in ['normal_B','fixed_K']])
compare=table(['SR阈值','B成功→新失败','B失败→新成功','双方成功','双方失败','Δpp [95%父图区间]'],[[t,paired['SR'+str(t)]['B_success_new_failure'],paired['SR'+str(t)]['B_failure_new_success'],paired['SR'+str(t)]['both_success'],paired['SR'+str(t)]['both_failure'],f"{paired['SR'+str(t)]['bootstrap']['delta']:+.2f} [{paired['SR'+str(t)]['bootstrap']['low95']:+.2f},{paired['SR'+str(t)]['bootstrap']['high95']:+.2f}]"] for t in [3,5]])
costtable=table(['方法','完整中位/P90 ms','峰值allocated MiB','VmRSS采样最大 MiB','ru_maxrss MiB'],[[name,fmt(cost[name]['median_ms'])+'/'+fmt(cost[name]['p90_ms']),fmt(cost[name]['peak_allocated_MiB']),fmt(cost[name]['peak_process_rss_MiB']),fmt(cost[name]['peak_process_highwater_rss_MiB'])] for name in ['normal_B','fixed_K']])
stagetable=table(['独立profile阶段','中位/P90 ms'],[[k,fmt(stage[k]['median'])+'/'+fmt(stage[k]['p90'])] for k in ['normal_recovery_for_live_K_ms','edge_D2H_index_and_audit_ms','selector_ms','selected_H2D_ms']])
failures=list(csv.DictReader((R/'summary/paired_failure_groups.csv').open()))
failuretable=table(['组','方法','图像对','实际GT5正确点均值','GT3正确点源/目标凸包均值','几何RMSE均值'],[[r['group'],r['path'],r['pairs'],f"{float(r['mean_correct5']):.4f}",f"{float(r['mean_GT3_source_hull']):.4f}/{float(r['mean_GT3_target_hull']):.4f}",f"{float(r['mean_rmse']):.4f}"] for r in failures])
report=f'''# 固定S2、逐对精确固定K的部分匹配对照

**精确最大权部分匹配没有改善当前B。** 952对全部保持同S2、同原始边分数、同逐对精定位入口K，全部目标值严格提高，但SR@5从30.57%下降到13.34%，正确点数量和覆盖也下降。结果支持下一步优先检查成员评分的几何判别能力，而不是继续仅优化这同一个评分目标的分配；它不能否定其他成员选择方向，也不构成新颖性或部署收益证明。

{quality}

## 版本、冻结与可行性审计

实际起点496e3eda9f257e9c1d2c0574232355fc842438c8，保留参考05272f889c9f682115981a9293f71f8597bb2c34之后的全部成员选择交付；起始工作区干净，新分支codex/member-selection-fixed-k-v1。实际正式运行提交 `{run['provenance']['running_revision']}`，结果提交与运行提交分开。本轮只新增7个实现/配置/测试/说明文件，没有改生产默认路径、权重、评分、压缩/CSR、关联、S2、定位、RANSAC或阈值，无训练、语义、归一化或参数搜索。

正式审计952对全部通过：B_n边集属于E_n、源/目标一对一、同边score逐值相同、无重复/非法成员/无效mask/非有限分数，K_n在精确容量以内。K_n来自**正常B经过冲突/P/F后、精定位前**的离散集合；最小{c['K']['min']:.0f}、最大{c['K']['max']:.0f}、均值{c['K']['mean']:.4f}，不是把均值157.7当固定参数。K一致率、边包含/双侧一对一通过率均100%，不可行与求解异常0。

E_n包含原S2所有有效非零描述子、finite原始比较边，不限原互选通过边，也不以非负阈值删候选。共1257948条，包含50条负分边；每对候选边均值{c['E']['mean']:.4f}、范围{c['E']['min']:.0f}–{c['E']['max']:.0f}，恰为原实际成员比较范围，无域外补边。负分求解支持由测试与实际E审计确认；本次新解选中的负分边为{shared['negative_edges_selected']}。

原评分由实际代码确认：原描述子q/k显式float后在BF16 autocast中torch.bmm得到的**原始输出值**，无额外normalize/温度/dual-softmax/代表概率相乘。本轮直接保留这次bmm矩阵，不重算一个近似分数。mask/成员来源由原S2/CSR认证，逐条核对有效区域和来源。

## 精确算法、数值和接入

采用单一主实现：**真实连通分量各基数精确枚举＋全局精确K动态规划**。实际S2分量之间没有共享成员，最大4×4；代码仍从真实成员图构建分量，跨域共享会先合并，超过4×4认证能力显式拒绝，不错误独立求解。局部枚举k=0…capacity；全局DP穷尽总基数K的分配，不各域选满、不固定原域内数量、不做满匹配截断。

原浮点score用as_integer_ratio无损编码为同一2次幂分母上的Python整数；**没有量化、扰动或目标近似**。枚举和DP目标全为精确整数加法/比较，原B是可行下界，要求新目标≥原B的精确分子，容差0。并列取canonical边ID集合词典序最小，输出复用B原source ID/target ID顺序；下游传回原score/dtype和association/domain，不传整数费用或内部bitset。

显式fixed_k_context先现场执行原B成员恢复一次获取K，同时保留已计算的局部矩阵；D2H/索引/审计→CPU精确求解→原选边score与来源H2D→共同localize_member_pairs。没有再次互选；旧默认入口不变。K=0合法空集，不可行显式异常；没有调阈值直到平均数量接近。

本次精定位有效性删除数：B={B['post_invalid_total']}，新方法={F['post_invalid_total']}；几何finite/负分过滤删除数：B={B['geometry_filtered_total']}，新方法={F['geometry_filtered_total']}。所以本次入口与最终输出点数逐对相同；这是本数据实际结果，并非对未来样本的强制补点规则。新集合不重新过旧互选，RANSAC输入顺序采用共同canonical规则。

## 目标、集合与名额重分配

- 952/952目标严格提高，没有不变集合；原B目标均值{B['per_pair_stats']['objective']['mean']:.6f}，新解{F['per_pair_stats']['objective']['mean']:.6f}。
- 逐对目标增量均值{c['objective_delta']['mean']:.6f}、中位{c['objective_delta']['median']:.6f}、范围{c['objective_delta']['min']:.6f}–{c['objective_delta']['max']:.6f}。
- 每对替换边数均值{c['replaced_edges']['mean']:.4f}，集合Jaccard均值{c['jaccard']['mean']:.4f}；原B的总评分均值距新最优约{(F['per_pair_stats']['objective']['mean']/B['per_pair_stats']['objective']['mean']-1)*100:.2f}%，数值上较近，但不能据此推出成员集合或几何质量接近。
- 各域输出数量变化共{c['changed_domains_total']}次，每对平均{c['changed_domains_per_pair']['mean']:.4f}个域；DP确实在分量间重分配K。全部域的原/新数量、每分量容量和基数前沿保留在domain_cardinality_changes.csv及原日志。未逐域锁住原数量。

## 对应质量与配准解释

{correspondence}

正确点按同一名义合成变换对实际预测点连续残差严格<3/<5px定义；精定位前用粗网格坐标，之后用原定位输出。**正确点数先逐样本直接统计，再求均值**，没有“平均点数×平均内点率”。错误数/比例、逐对点数和双侧空间覆盖一并保存；凸包均值按图像面积[0,255]²归一化，GT3正确子集与所有点区分。

{compare}

配准SR沿用固定16×16可见probe的变换RMSE阈值，失败全部在952分母；上表RMSE中位/P90只含求解成功样本。两种方法均952个几何估计有效，不代表952个配准成功。新解更高相似度伴随正确点减少、正确点空间覆盖缩小及SR降低，不能把相似度最优当几何最优。

共享原成员边共{shared['counts']['shared_pairs']}条，其中源/粗目标/精目标/有效性/原分数/association全部逐值相同的有{shared['counts']['shared_all_fields_exact']}条；精目标差异最大{shared['target_delta_max_px']:.8f}px。相同成员上的精定位行为审计说明见shared_pair_refinement.json。这里可以确认旧后端没有被更换；最终几何的输入集合已经改变，故RANSAC结果变化不能归结为求解器错误。

{failuretable}

202对“B成功→新失败”中，新方法的正确点数量与覆盖同时下降；38对反向改善也保留，不只展示失败。个别样本覆盖变小仍改善，不能仅凭全体均值断言单一空间机制。当前证据支持“原评分的联合最优选择偏离几何有用性”，但没有证明评分失配、名额重分配、错误点空间结构中哪一个是唯一中介。

## 成本：现场生成K，不用缓存伪装部署

{costtable}

RTX5090 GPU4、BF16 autocast、batch1、Torch线程4、同固定24对，预热3次/对、测5次/对，共120记录/方法，两个独立新进程单模型并独占GPU检查。CPU uint8图像/掩码→归一化/哈希/H2D→特征/CSR/关联/S2→原B恢复获得K→原矩阵D2H及索引审计→精确选择→H2D→精定位→D2H/过滤/仿射。排除磁盘、模型加载、合成warp与GT，前后CUDA同步。完整新耗时**包含正常B恢复生成K**，没有借用已缓存K或特征。相比B的中位延迟增加{(cost['fixed_K']['median_ms']/cost['normal_B']['median_ms']-1)*100:.2f}%，不构成加速。

{stagetable}

这些是另外24次同步profile，不能相加阶段中位数当E2E；profile点对/几何与主调用零差异。纯选择器中位/P90为{stage['selector_ms']['median']:.4f}/{stage['selector_ms']['p90']:.4f}ms；原B现场恢复生成K为{stage['normal_recovery_for_live_K_ms']['median']:.4f}/{stage['normal_recovery_for_live_K_ms']['p90']:.4f}ms；后者之外还有共同特征/CSR/S2成本，已在E2E中包含。

缓存可行性audit从历史原边读取/验证并求解952对耗时{cost['cached_audit']['wall_seconds']:.4f}s，纯缓存边求解中位/P90为{cost['cached_audit']['cached_solver_ms']['median']:.4f}/{cost['cached_audit']['cached_solver_ms']['p90']:.4f}ms，**不是部署时延**。历史缓存初次完整生成属于已交付诊断运行，不把这次读缓存时间冒充生成成本；本轮现场normal_B完整成本和原恢复生成K的阶段成本都另报。

额外CPU选择器Python分配峰值用单独tracemalloc调用测量，中位{stage['selector_python_peak_MiB']['median']:.4f}MiB、最大{stage['selector_python_peak_MiB']['max']:.4f}MiB；这不是进程总RSS或native内存的完整峰值。表中VmRSS采样最大来自/proc/self/status，ru_maxrss来自getrusage，包含模型/初始化和共享页；两种Linux接口存在记账/更新时间差，不能把数值直接当“纯选择器内存”或精确相减（本次也未强行校正它们）。峰值allocated为GPU实际分配，reserved逐次在timing.json单列。失败/超时数0；未设截断超时，不删除慢调用，阶段最大值及全部120记录保留。

## 验收、复现与已知限制

完整套件333 passed、1 skipped（新增13项，包含改变/移除离线GT的隔离测试）；最初正式运行提交上的套件为332 passed、1 skipped，新增GT隔离测试在后续c88c048提交单独加入、完整套件重跑通过，功能代码没有改变；覆盖各K稠密/稀疏/矩形暴力枚举、负分/全负/零、K=0/最大/非法/不可行、空图/禁边/重复/非有限、满匹配截断反例、并列确定性、跨域共享成员真实合并、二进制精确微差、来源/坐标/原模式回归及无GT签名。skip是既有缺transformers的teacher测试，未下载模型。缓存审计→单对冒烟→24历史回归→952→独立正式测速全部完成。所有参数/BN buffer零变化，生产源码及数据/权重SHA核验，选择器不接收GT；真值仅在完整预测和几何之后用于离线评价。

该952是反复参与诊断的开发评价材料，不称新的独立测试集。配对区间按238个核验512分发父图重采样2000次、固定seed，上级卫星scene相关性未知；不将区间解释成排除了所有相关性或证明因果。

已实现：一个精确固定K求解器及显式推理入口、现场K成本计入、全部约束/质量/成本交付。已测试：上述13项加旧套件。已实际跑完：952审计与完整对照、24对回归和两条独立成本测量。尚未验证：大于4×4真实连通分量、多设备/多轮测速、生产并发服务、未知scene独立性；没有改变评分的对照，不能证明未来更有判别力的评分也会失败。

历史匈牙利满分配、截断、几何筛选和GT Oracle没有并入主对照；它们基数或选择约束不同。本次结果只针对原评分下的精确部分匹配，不等于“成员选择方向无效”。下一轮若继续，应先研究成员评分的几何判别能力，并在独立开发材料上定义方案；本轮不自动加入新评分、归一化、几何、语义或训练。

[REPRODUCE_zh.md](REPRODUCE_zh.md)给出完整命令、配置及来源；[REVIEW.md](REVIEW.md)定位实现。逐对指标、精确约束、目标差、共享边、各域基数和失败分组在summary目录；原始结果、所有前沿、来源标识在full952/pairs，缓存审计在feasibility/audit.json。选择器及统计器复算全部原目标/矩阵/内点；原始分数和边集始终可追溯。

![质量、目标、覆盖与现场K完整成本](summary_figure.png)

'''
for case in j('summary/cases.json'):report+=f"![{case['pair_id']} {case['label']}](case_{case['index']:04d}.png)\n\n"
report+='已完成并停止，等待代码审查；默认生产B仍是原始局部双向选择。\n'
(R/'report.md').write_text(report)
print('Wrote fixed-K report')

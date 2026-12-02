"""Report fixed strategies as defined, without post-result tuning or selection."""
import csv,json,gzip
from fractions import Fraction
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parent
j=lambda name:json.loads((R/name).read_text())
names=['B','D0','G0','C','Q','E1','E2','E3','A_anchor','A_anchor_explorer']
def num(v):return '—' if v is None else f'{v:.4f}' if isinstance(v,float) else str(v)
def pct(v):return f'{100*v:.2f}%'
def table(headers,rows):return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |',*['| '+' | '.join(map(str,row))+' |' for row in rows]])
anchor_same=0;anchor_backend_same=0
for f in (R/'full952/pairs').glob('*.gz'):
 with gzip.open(f,'rt') as z:r=json.load(z)
 anchor_same+=r['paths']['A_anchor']['selected_records']==r['paths']['B']['selected_records']
 anchor_backend_same+=r['paths']['A_anchor']['points']==r['paths']['B']['points'] and r['paths']['A_anchor']['estimation']==r['paths']['B']['estimation']
m=j('summary/metrics.json');p=j('summary/paired_comparisons.json');cost=j('summary/cost_summary.json');audit=j('summary/audit.json');run=j('full952/run_summary.json');cases=j('summary/cases.json')
mean=lambda n,k:m[n]['per_pair_stats'][k]['mean']
main=table(['方法','类型','SR@3 / SR@5','实际GT5正确点均值','几何求解成功/失败','RMSE中位/P90 px','入口/有效输出均值'],[[n,'集合级' if n.startswith('A_') else '原B' if n=='B' else '固定M_d(k)',pct(m[n]['success_rate@3px'])+' / '+pct(m[n]['success_rate@5px']),num(mean(n,'correct5')),str(m[n]['solved_pairs'])+'/'+str(m[n]['failed_pairs']),num(m[n]['solved_median_rmse_px'])+'/'+num(m[n]['solved_p90_rmse_px']),num(mean(n,'K'))+'/'+num(mean(n,'post_points'))] for n in names])
paired_table=table(['比较（前减后）','SR@5 Δpp [父图95%区间]','实际GT5点差 [区间]','正确源格数差 [区间]','正确目标格数差 [区间]'],[[key,*[f"{v[k]['delta']:+.3f} [{v[k]['CI95_low']:+.3f},{v[k]['CI95_high']:+.3f}]" for k in ['SR5','correct5','correct_source_occupied','correct_target_occupied']]] for key,v in p.items() if key.endswith('-C') or key in ['C-B','A_anchor_explorer-A_anchor']])
b_table=table(['比较B','SR@5 Δpp [95%区间]','GT5点均值差'],[[n,f"{p[n+'-B']['SR5']['delta']:+.3f} [{p[n+'-B']['SR5']['CI95_low']:+.3f},{p[n+'-B']['SR5']['CI95_high']:+.3f}]",f"{p[n+'-B']['correct5']['delta']:+.3f}"] for n in names[4:]])
cover=table(['方法','粗点源/目标占用格','正确源/目标占用格','正确源/目标凸包','有输出域/清空域均值','域名额HHI'],[[n,num(mean(n,'coarse_source_occupied'))+'/'+num(mean(n,'coarse_target_occupied')),num(mean(n,'correct_source_occupied'))+'/'+num(mean(n,'correct_target_occupied')),num(mean(n,'correct_source_hull'))+'/'+num(mean(n,'correct_target_hull')),num(mean(n,'active_domains'))+'/'+num(mean(n,'emptied_vs_B')),num(mean(n,'domain_HHI'))] for n in names])
objectives=list(csv.DictReader((R/'summary/strategy_objectives.csv').open()))
objrows=[]
for n in names:
 rr=[r for r in objectives if r['path']==n]
 e2=[list(map(Fraction,json.loads(r['E2_objective']))) for r in rr];e3=[json.loads(r['E3_objective']) for r in rr]
 objrows.append([n,num(mean(n,'raw_score')),num(mean(n,'centered_score')),num(mean(n,'Q_score')),num(mean(n,'E1_score')),num(float(sum(v[0] for v in e2)/len(e2)))+'/'+num(float(sum(v[1] for v in e2)/len(e2))),'/'.join(num(float(np.mean([v[k] for v in e3]))) for k in range(3))])
objtable=table(['方法','原始总分','C目标','Q目标','E1目标','E2互选数/比例和','E3唯一支持/互选/负替代'],objrows)
aa=list(csv.DictReader((R/'summary/A_summary.csv').open()));atable=table(['A模式','实际Anchor/Explorer均值','容量避让总次数','回退/异常样本','相对G0原分数损失均值'],[[n,num(float(np.mean([int(r['anchor']) for r in aa if r['path']==n])))+'/'+num(float(np.mean([int(r['explorer']) for r in aa if r['path']==n]))),sum(int(r['capacity_avoidances']) for r in aa if r['path']==n),sum(r['fallbacks']!='[]' or r['status']!='complete' for r in aa if r['path']==n),num(float(np.mean([float(r['raw_loss_vs_G0']) for r in aa if r['path']==n])))] for n in ['A_anchor','A_anchor_explorer']])
times=table(['方法','现场B/K ms','局部枚举 ms','竞争统计 ms','分配/集合选择 ms','共同后端 ms','完整中位/P90 ms','峰值allocated中位 MiB'],[[n,*[num(cost[n][k]['median']) for k in ['live_B_K_and_backend_ms','local_enumeration_ms','competition_table_ms','allocation_ms','common_backend_ms']],num(cost[n]['end_to_end_ms']['median'])+'/'+num(cost[n]['end_to_end_ms']['p90']),num(cost[n]['peak_allocated_MiB']['median'])] for n in names])
cross=list(csv.DictReader((R/'summary/success_cross_tables.csv').open()));cross_table=table(['比较','双方SR5成功','仅前成功','仅后成功','双方失败'],[[n+'-C',*[next(int(r['pairs']) for r in cross if r['comparison']==n+'-C' and r['threshold']=='5' and int(r['first_success'])==x and int(r['second_success'])==y) for x,y in [(1,1),(1,0),(0,1),(0,0)]]] for n in names[4:]])
strata=list(csv.DictReader((R/'summary/stratified_results.csv').open()));strata_table=table(['分层轴','组','方法','对数','SR@5','相对C Δpp','GT5点均值'],[[r['axis'],r['stratum'],r['path'],r['pairs'],num(float(r['SR5'])),num(float(r['delta_SR5_vs_C'])),num(float(r['correct5']))] for r in strata if r['path'] in ['C','Q','E1','E2','E3','A_anchor_explorer']])
conclusions=[]
for n in names[4:]:
 d=p[n+'-C']['SR5'];status='区间整体为正' if d['CI95_low']>0 else '区间整体为负' if d['CI95_high']<0 else '区间包含0'
 conclusions.append(f"- {n}−C：SR@5 {d['delta']:+.4f}pp，95%区间[{d['CI95_low']:+.4f},{d['CI95_high']:+.4f}]（{status}）；实际GT5点差 {p[n+'-C']['correct5']['delta']:+.4f}。")
report=f'''# Q/E/A 跨域与集合级分配：固定952对评价

本轮完成十种方法、无训练且选择不使用GT的冻结评价。生产B未修改。Q/E保持原M_d(k)，A单列集合级选择，不声称纯跨域重评分或全局最优。所有方法保留逐对原K、原E、原分数及同一细定位/过滤/仿射。

{main}

## 实际定义、温度与共同参照

从干净31adcf7新建codex/cross-domain-allocation-strategies-v1。上轮实际执行d0ff92c与交付31adcf7仅差结果目录，计算代码一致。本轮实际运行 `{run['provenance']['running_revision']}`；最终交付提交由 `git log -1 --format=%H -- reports/cross-domain-allocation-strategies-v1/report.md` 解析，结果提交与运行代码提交分开，主表执行后十方法计算文件保持不变；另补独立可选Q_full入口/模块/测试和本结果目录，Q_full未进入主表或成本。

B原算法；D0逐域原B数量；G0原始评分全局固定K；C沿用精确域均值中心化。本轮B/D0/G0/C集合、细定位输出和最终几何逐值复现上一轮，未混入更早历史G的不同并列规则。

Q温度固定 **0.042919810861349106**，复用检查点代表关联exp(log_temperature).clamp(.02,.5)；原成员阶段无显式温度，不把它说成原成员分数曾经温度化。全部有效稀疏E分别行/列log-softmax，q为两个log概率之和。Q只累计规范M_d(k)中的q，不改变域内集合，不向后端传q。

E1为-k乘两侧平均归一化熵惩罚，单元素熵0；E2为总互选数优先、比例和次优的精确字典序（比例共同分母12）；E3为唯一行/列最大支持数之和优先、非冲突互选数次优、负的去重冲突替代边数第三。没有E之间加权，也没有原score作为隐藏次目标。定义在24/952前写入配置，具体公式和边界见REPRODUCE。

A_anchor按稳定互选标志、q、原score、代表概率、成员ID字典序选K条；A_anchor_explorer前floor(K/2)条Anchor，剩余Explorer按当前集合新增双侧格、最近距离、域使用量及Anchor次序选边。每条边先检查原剩余图是否还能补到K。它是可行性保护贪心，非全局最优，未用GT/最终细定位或几何做选择。A没有单个可与Q/E比较的标量“集合最优目标”；其实际增益序列、原总分及代价分别记录。

## 配对结果：必须结合正确点、覆盖和成本

{paired_table}

{b_table}

按238个已核验父图（各4patch）做2000次配对cluster bootstrap，seed20261125；所有方法保持同次抽样配对。上层原scene相关性未知。952为反复使用诊断材料，不是独立测试集；区间也不能消除已参与设计的偏差。主比较按预定的Q/E/A−C及相对B报告，未据点估计择优修改配置。

## 空间和名额结构

{cover}

粗坐标覆盖用选择前实际成员，不用锚点或域中心；网格沿用4×4，clip(int(x/255*4),0,3)。正确点覆盖使用实际细定位后GT5标签，不能把粗残差冒充精化GT5。格数、凸包及HHI刻画不同性质；HHI越高越集中，无点时为null。域输出数量不能替代图像空间覆盖。

{atable}

A_anchor与B在{anchor_same}/952对成员集合相同，实际细定位与最终几何在{anchor_backend_same}/952对相同；它在此清单上复现B，不构成新方法独立优势。当前K已由原B给出，而Anchor首先选择原互选支持，因此该等价需要单独揭示。A_anchor_explorer对A_anchor/B才直接检验替换半数稳定候选后的集合互补效果。

A的完整轨迹和候选排除原因均可追溯：每条E边恰在已选或排除分区一次。容量避让不是GT回退，端点冲突、容量阻塞、最终冲突和预算满分别记录；没有隐式改K或换B。半数比例没有根据配准质量变化。

## 优化目标与原分数分开

{objtable}

不同列的值不能直接比大小判优。Q/E1的log/entropy派生值在CPU binary64计算，再按实际二进制表示无损转整数DP，最优仅针对记录目标，不宣称对实数log的符号最优。原始BF16成员分数及特征未重算。E2/E3使用有理数/整数结构字典序。所有方法后端只接收原s_e。

逐域表记录行列原始/归一化熵、q范围、有效边数、结构容量曲线和十方法名额。A轨迹记录Anchor key、新增双侧格、最近距离、域已用数、原score及相对剩余最高score的差；最终相对G0原分数损失单列，不能把新增删除边任意配对。

## 评价、失败和GT隔离

SR@t以原固定16×16有效探针上的估计仿射对GT前向位置RMSE严格<t px判定。分母全部952，求解失败照常不成功；RMSE中位/P90仅含求解成功样本。实际GT5点为真实共同细定位输出光学源→augSAR目标的连续残差<5px，方向/单位与前轮一致；同时保留可评价GT计数、域外/无效投影标记。

24对开/关捕获B逐值相同，且将请求剥离为原E/B记录/粗坐标/配置后重放选择完全一致。全952从原缓存独立重选所有方法、核对A步骤与完整候选分区，再重放原RANSAC及共有边细定位一致性；原始分数、E、K、一对一、规范M_d(k)均通过显式异常审计。选择器API没有GT、细定位或几何输入；当前GT只在全方法选完并拟合后离线使用。

新方法求解器异常{audit['solver_exceptions']}，超时{audit['timeouts']}，不可行{audit['selection_infeasible']}；A实际回退样本{audit['A_fallbacks']}，容量避让共{audit['A_capacity_avoidances']}次。没有原生H调用、没有失败样本删除。若硬约束失败，入口会写blocking_failure并停止完整结论；原几何失败则留在主表。

{cross_table}

## 实际成本（单独cost24，无GT）

{times}

固定RTX5090、BF16/batch1、Torch4线程，CPU派生统计binary64；3个固定B预热、每方法24对各1次，CUDA块前后同步。完整成本含现场B取得K/候选、输入预处理/哈希/H2D、坐标D2H、局部表、该方法的竞争统计及分配、共同细定位、原过滤和最终几何；不含磁盘/模型加载/合成warp、GT评价、历史回归和结果序列化。B按原入口，C独立测旧C，不把其他策略开销摊入它。峰值allocated含常驻模型、审计快照和缓存。中位分段之和不等于完整中位；这是带审计的研究成本，不冒称生产部署速度。新Q/E/A入口会构建共享竞争及结构曲线表，成本包含这些未作部署裁剪的准备步骤；没有用离线缓存重放冒充端到端时延。

## 分层

域数、候选边数及G0−B几何RMSE差各按离线三等频分组，边界在strata_boundaries.json；另报告B成功/G0失败组。分层用于解释，不反向改变候选或方法参数。完整所有十方法分层CSV已交付，以下展示C及新方法。

{strata_table}

## 结果解释与停止边界

{chr(10).join(conclusions)}

当前直接证据：Q、E1、E3相对C的SR@5配对区间整体为负；E2和两种A相对C的SR@5区间包含0，没有任何新策略在该口径下显示稳定优于C。E2点估计接近C，但实际GT5点比C少5.44，不能当作全面持平。

E1尤其说明“更多正确点不等于更好配准”：实际GT5点比C多0.93（配对区间为正），但正确源格数少2.14、有输出域从C的70.81降为40.54，SR@5少6.72pp。这支持本具体熵惩罚将名额集中到较少域/区域的解释，但未证明它是唯一原因或所有熵策略无效。

A_anchor严格等同B。Explorer替换半数Anchor后，相对Anchor/B的实际GT5点少2.71，正确源/目标格数分别少0.121/0.148，而正确双侧凸包小幅增加；SR@5差−0.63pp区间包含0。粗格覆盖没有变化，所以不能说Explorer创造了更多粗格覆盖；其分散距离收益并未转化为更高正确点数或稳定SR收益。

本轮优先保留C作受控研究参照，结合独立材料进一步核对域级偏移和有效空间支撑；不据此宣称C是上限，也不从这952上继续调整温度、比例或结构权重。若独立材料显示Q/E/A稳定恢复正确点与SR，或预先固定的更合适结构定义改变这些趋势，应重新评估优先级。以上是本轮具体定义的诊断，不是整个结构方向的否定。

以上只能评价本轮预定义的具体操作化定义。Q若优于C才支持其双向竞争信息更有用；E若优于C才支持这些域结构目标有收益；A还须比较A_anchor_explorer对A_anchor，才能区分互补阶段与Anchor本身。若覆盖增加但SR/正确点下降，几何多样性并不等于正确性。若均未稳定优于C，也不证明C是上限或整个结构方向无效。任何方法点估计超过B，还须结合父图区间、正确点的双侧格数/凸包、成本及独立材料，不能宣布稳定优势或新颖性。

本轮无C/Q/E/A组合、无阈值/温度/比例搜索、无训练或新网络。可选Q_full有独立诊断模块/CLI及3项单测，未运行952或成本；Geo仅接口工程预审，未实现或混入主表。新Q/E/A不调用上轮H，H历史原生崩溃和其回退记录未被覆盖。

## 交付与审查

最终379 passed、1 skipped（14项主策略新增测试＋3项可选Q_full测试）；主表正式启动前门禁为376 passed、1 skipped；skip为既有可选教师依赖缺失，没有新增下载。实际运行源码和配置hash在provenance/version；逐对清单、父图、历史缓存hash和全部方法结果可追溯。REVIEW列新增文件和关键接口，REPRODUCE含完整命令及冻结公式。

最初8972818尝试为补齐A最终候选排除原因记录而主动停止，旧不完整记录保留于runs，不用于科学主表。c545b98仅补审计分区，不改选择公式；本交付24和952从新提交重新完整运行，不拼接历史片段。

[复现说明](REPRODUCE_zh.md) · [代码审查](REVIEW.md)。完成后停止，等待code review，默认生产B保持不变。

![策略主表、正确点、空间结构与成本](strategies_summary.png)

## 代表案例

每个新方法相对C的改善/退化按满足条件最小index，避免重复；最后展示全方法SR相同且RMSE跨度<1px的样本，若不存在则明确退化为仅SR状态相同的案例。不是看图后挑支持某解释的样本。

'''
for case in cases:report+=f"![{case['label']}](case_{case['label']}_{case['index']:04d}.png)\n\n"
(R/'report.md').write_text(report);print('Saved fixed-strategies report')

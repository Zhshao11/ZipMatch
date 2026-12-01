"""Build a result report from saved metrics, never tune allocation parameters."""
from pathlib import Path
import csv,json
R=Path(__file__).resolve().parent
read=lambda name:json.loads((R/name).read_text())
methods=['B','D0','G0','C','H']
def num(v):return '—' if v is None else f'{v:.4f}' if isinstance(v,float) else str(v)
def percent(v):return f'{v*100:.2f}%'
def table(headers,rows):return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |',*['| '+' | '.join(map(str,row))+' |' for row in rows]])
m=read('summary/metrics.json');paired=read('summary/paired_comparisons.json');solver=read('summary/solver_summary.json');audit=read('summary/audit.json');cost=read('summary/cost_summary.json');run=read('full952/run_summary.json');cases=read('summary/cases.json')
stat=lambda n,k:m[n]['per_pair_stats'][k]['mean']
main=table(['方法','SR@3 / SR@5','实际GT5点均值','入口/细定位有效均值','求解成功/失败','几何RMSE中位/P90 px','原始总分均值','中心化目标均值'],[[n,percent(m[n]['success_rate@3px'])+' / '+percent(m[n]['success_rate@5px']),num(stat(n,'correct5')),num(stat(n,'K'))+'/'+num(stat(n,'post_points')),str(m[n]['solved_pairs'])+'/'+str(m[n]['failed_pairs']),num(m[n]['solved_median_rmse_px'])+'/'+num(m[n]['solved_p90_rmse_px']),num(stat(n,'raw_score')),num(stat(n,'centered_score'))] for n in methods])
ci_table=table(['比较（前减后）','SR@5 Δpp [95%区间]','实际GT5点均值差 [区间]','正确源格数差 [区间]','正确目标格数差 [区间]'],[[key,*[f"{v[k]['delta']:+.3f} [{v[k]['CI95_low']:+.3f},{v[k]['CI95_high']:+.3f}]" for k in ['SR5','correct5','correct_source_occupied','correct_target_occupied']]] for key,v in paired.items()])
coverage=table(['方法','粗成员源/目标占用格数','粗成员源/目标HHI','实际GT5正确源/目标格数','GT5正确源/目标凸包面积','有输出域/被清空域均值','域输出HHI均值'],[[n,num(stat(n,'coarse_source_occupied'))+'/'+num(stat(n,'coarse_target_occupied')),num(stat(n,'coarse_source_HHI'))+'/'+num(stat(n,'coarse_target_HHI')),num(stat(n,'correct_source_occupied'))+'/'+num(stat(n,'correct_target_occupied')),num(stat(n,'correct_source_hull'))+'/'+num(stat(n,'correct_target_hull')),num(stat(n,'active_domains'))+'/'+num(stat(n,'emptied_vs_B')),num(stat(n,'domain_HHI'))] for n in methods])
timecols=['live_B_K_and_backend_ms','actual_coordinates_D2H_ms','local_enumeration_ms','mean_coverage_table_ms','G0_DP_ms','C_DP_ms','H_solve_ms','selected_backend_ms','end_to_end_ms']
times=table(['方法','现场B/K ms','坐标/D2H ms','局部枚举 ms','均值/覆盖表 ms','G0 DP ms','C DP ms','H含IPC ms','共同后端 ms','完整中位/P90 ms','峰值allocated中位 MiB'],[[n,*[num(cost[n][k]['median']) for k in timecols[:-1]],num(cost[n]['end_to_end_ms']['median'])+'/'+num(cost[n]['end_to_end_ms']['p90']),num(cost[n]['peak_allocated_MiB']['median'])] for n in methods])
cross=list(csv.DictReader((R/'summary/success_cross_tables.csv').open()))
cross_table=table(['比较','阈值','双方成功','仅前成功','仅后成功','双方失败'],[[key,t,*[next(int(r['pairs']) for r in cross if r['comparison']==key and int(r['threshold'])==t and int(r['first_success'])==x and int(r['second_success'])==y) for x,y in [(1,1),(1,0),(0,1),(0,0)]]] for key in paired for t in [3,5]])
changes=list(csv.DictReader((R/'summary/per_pair_change_counts.csv').open()))
change_table=table(['比较','指标','提高/不变/下降图像对数'],[[r['comparison'],r['metric'],r['increased']+'/'+r['same']+'/'+r['decreased']] for r in changes if r['comparison'] in ['C-G0','H-G0','C-B','H-B'] and r['metric'] in ['correct5','correct_source_hull','correct_target_hull','coarse_source_occupied','coarse_target_occupied']])
def direction(method):
    d=paired[method+'-G0']['SR5']
    return '配对95%区间整体为正' if d['CI95_low']>0 else '配对95%区间整体为负' if d['CI95_high']<0 else '配对95%区间包含0'
conclusions=[]
for n in ['C','H']:
    v=paired[n+'-G0'];conclusions.append(f"{n}相对G0：SR@5 {v['SR5']['delta']:+.4f}pp（{direction(n)}），实际GT5点 {v['correct5']['delta']:+.4f}，正确源/目标格数 {v['correct_source_occupied']['delta']:+.4f}/{v['correct_target_occupied']['delta']:+.4f}。")
overview='\n\n'.join(conclusions)
interpretation='''C相对G0的SR、实际正确点和正确双侧占用均改善，支持“去掉域级加性偏移是有用的这个具体控制”。但C相对B的SR@5差值95%区间包含0；相对D0的区间下界恰为0，也不应宣称稳定显著超过D0。C的正确点更多，正确源/目标占用格数却仍低于B及D0；另一方面，GT5正确点双侧凸包面积高于B（源+0.0120、目标+0.0122，两个配对95%区间均为正）。因此离散占用格数与几何外包范围给出不同信息，不能笼统称正确覆盖整体变差，也不能把更大凸包自动等同于更均匀或更有效支撑。本轮不宣布C已全面胜过生产B，更不宣称已解决全部校准问题。

H精确满足粗成员双侧格数下界，实际正确点占用相对G0有所增加；但正确点总数与SR@5的配对区间均包含0，尚无稳定质量恢复证据。它只说明这个覆盖格数下界不充分，不能推断所有空间覆盖控制无用，也不能反推原评分没有问题。

下一轮优先复核域级加性偏移控制为何增加正确点，以及C的离散占用区域为何减少、凸包范围却增加；使用独立开发材料复核是必要步骤。若独立材料上C优势消失，或错误域同样从均值中心化获益，则应重新评估域质量信息与域内排序；如果更贴近几何构型的预先固定覆盖指标能在原评分下稳定恢复质量，则应提高覆盖研究的优先级。本轮不实施新的评分、覆盖规则或组合。'''

report=f'''# 跨域名额分配控制 C/H：冻结952对评价

本轮完成 B、统一域内规则的 D0/G0、精确域均值中心化 C、原评分双侧覆盖约束 H。生产 B 未改，没有训练、GT选边、新域内评分、标准差/温度搜索、C+H组合或候选/预算扩张。

{overview}

## 版本与方法可比性

上一轮实际执行 `5c087ee194398eac12906267edd22a44c4585751`，最终交付 `c7e847ff36e861f617c9459bcf790759a6f1cf92`；核对二者仅差报告与结果脚本，计算源文件完全一致。本轮基于干净c7e847f创建 `codex/cross-domain-allocation-controls-v1`。本轮实际完整运行 `{run['provenance']['running_revision']}`；最终结果提交与实际执行提交分开记录，提交差异不得冒充新一次推理。

共同M_d(k)沿用原精确局部枚举、原分数与成员ID并列。D0固定原B每域k；G0/C/H只有跨域名额主目标/约束不同。全局并列固定为按原域ID排序k向量的稳定字典序，H锁住原整数主目标后按12域base5块依次定解，没有epsilon。

因此D0与历史D不同集合的样本为{audit['history_D_changed']}；G0与历史G不同集合为{audit['history_G_changed']}。本轮全部新对照现场执行同一细定位和最终几何，未把历史G指标改名为G0。历史缓存逐对hash、现场E及原score精确相等，B输出逐值相同。

目前最明确的结论是：中心化对G0有帮助，但不能据此宣称C稳定优于B；简单双侧格数下界没有恢复主要质量。

## 主结果及评价口径

{main}

SR@t：原固定16×16有效探针上估计仿射与GT前向位置误差RMSE严格<t px。全部952对留在分母；求解或评价失败均不成功。几何RMSE中位/P90仅对求解成功样本。点级GT5是实际共同细定位后光学源→augSAR目标的连续残差<5px，不是样本级SR，也不是粗网格名义标签。沿用旧残差口径，同时另存GT可评价点与无效投影原因，不静默删除。

原始分数与中心化目标是不同目标，不能跨列比较数值大小并判断好坏。C向后端传原score，不传中心化分数；H保持原评分。总K逐样本完全相同，后端原有拒配/负分过滤照常保留，不补点。

## 父图配对区间与逐对变化

{ci_table}

{change_table}

按238个已核验512分发父图（每图4patch）聚类配对重采样2000次，seed20261125，所有方法共享抽样，保持配对关系。父图以上原始scene依赖未知仍是限制。952是反复使用的诊断材料，不能称独立泛化验证；这些区间不消除选择偏差或上级scene相关性。

## 空间覆盖与名额

{coverage}

沿用4×4图像覆盖网格，`clip(int(x/255*4),0,3)`。H只用推理可得实际粗成员坐标，绝不以锚点/支持域中心、细定位后坐标或GT正确点代替。L_src/L_tgt来自D0的双侧粗点格数。占用格数、域数量、正确点凸包及HHI不是同一个指标；HHI越大越集中，无点时集中度为null。

逐域`per_domain_allocations.csv`提供每个方法k、相对B/G0名额变化和实际GT5数。`coverage.csv`保存双侧所有/正确输出的16格直方图、HHI、熵、凸包；逐对表另存全部粗成员覆盖。不用平均点数×平均正确率估计正确点数。

## H约束、状态及数值审计

H状态：`{json.dumps(solver['statuses'],ensure_ascii=False)}`。主目标有证书{solver['primary_certified']}/952，并列定解完成{solver['canonical_complete']}/952；输出仍为D0的{solver['returned_D0']}对，原始目标未改善D0的{solver['initial_objective_unimproved']}对；异常{solver['exceptions']}。异常为index320/398/544（pair321/399/545），均为CPU原生库abort，无超时；这些样本的D0是明确的可行返回，不是最优解。全部保留在主表，不只报告最优子集。

每域一个z_dk、总K固定；每侧16个y以双向OR约束精确关联实际M_d(k)成员占用，不能空造格子。实际D0 warm start；G0若满足覆盖即可达到精确DP上界。所有返回解精确核验E包含、原score、一对一、每域M_d(k)、双侧下界，以及raw(G0)≥raw(H)≥raw(D0)。原float以无损整数/2^e表示，审计容差0。

C均值用每域全部E_d边，不只用互选/正边。候选数LCM作额外整数缩放；实际LCM和分子/分母位宽在`numerical_audit.csv`，汇总`audit.json`。本轮候选数LCM范围16–48，中心化分母最大25bits、单域中心化分子最大24bits；没有出现不可控共同分母增长。固定k的原始最优集合因减常数不变，近并列与不同候选数单测核验。H原整数目标除公因子后绝对和<2^50，逐对数值安全范围另存；未四舍五入重算评分。

HiGHS1.8.0（SciPy1.15.3现有私有绑定）单线程、seed20261125、parallel off、相对/绝对MIP gap=0、可行性容差1e-7、单对60秒总墙钟预算。启动/IPC包含在预算内。MIP optimal是浮点接口求解器证书，返回解的整数可行性/目标另作精确复核；不能冒充独立有理数最优证明。逐对保存原生dual bound/gap、整数上界、incumbent、时间、原始状态、并列完成状态；求解/超时有合法初解时保留并明确标注。

## 共同后端与GT隔离

选边接口只接收原E、B入口记录、原Coordinates导出的实际粗成员坐标和固定配置，不接收图像GT、细定位输出或几何结果。先生成全部选择并完成各自原后端，再进入本轮GT评价。改变/移除GT的选择接口回归与独立重放通过。

24对诊断开/关B逐值相同；全952现场B对冻结输出逐值相同。共有成员边原细定位输出逐值一致；原RANSAC在独立汇总时再重放一致。入口、细定位无效、score过滤、最终几何输入和内点数量逐对保存在`downstream_counts.csv`，未通过补点保持数量。

## 成本：单独无GT推理测量

{times}

完整成本包含现场B提取/代表关联/原成员选择以取得K（及B后端实际开销），实际成员坐标D2H、局部表、分配、共同细定位、过滤、坐标传输及最终原仿射。H还包含D0覆盖参照、G0上界及CPU子进程启动/IPC；C不执行H。它们是依赖B/D0的机制控制，不能称独立部署算法。缓存hash回归、离线GT审计、磁盘/模型加载/合成warp不计入该表。全量评价的GT审计墙钟单独存各pair日志，绝不混成推理时间。

RTX5090，同BF16/batch1，Torch4线程、HiGHS1线程；固定3对B预热、24对逐方法单独完整调用，各1次，CUDA块前后同步。分段中位数之和不等于完整中位数。allocated峰值含常驻模型、审计状态快照和共享推理缓存，非部署最小显存。此为Python审计下的机制控制成本，不与历史normal延迟作生产快慢结论。

## 工程故障与实际完整运行

最初 `16f2882` 的长寿命原生求解尝试在保存320对后发生 `double free or corruption (!prev)`，没有完整summary；根因未定位，不归咎于特定库，不作为方法质量失败。原始不完整记录保留于远端runs；详见`incident.json`。之后只增加单样本CPU原生求解生命周期隔离，数学模型、分数、精度、预算、seed及阈值不变。重新过24门禁并从头完整952，没有拼接结果。隔离/启动成本完整计入H，超时/异常测试覆盖。

## 解释边界与下一步

{interpretation}

{overview}

对C：若正确点、正确覆盖和SR共同改善，支持去掉域级加性偏置是有用的这个具体控制；不能宣称所有校准问题已解决。若指标不一致，分别陈述，不能只报SR。对H：粗成员双侧格数受保护不等于正确点/几何支撑受保护；若覆盖增加但质量不增，支持简单覆盖下界不足或会保留低质量对应，不能反推评分完全没有问题。二者都不足以达到B/D0时，也不能否定全部跨域分配策略。

不进行C+H组合、网络训练、阈值/温度或精度搜索；本轮只评价预先指定两控制，不宣称创新或独立数据泛化。后续优先级必须结合配对区间、正确点与空间支撑，而不是从此952上反复择优。本轮停止等待code review。

## 逐对成功/失败交叉表

{cross_table}

## 交付与审查

测试362 passed、1 skipped（新增15项）；skip为既有可选教师依赖缺失，未安装/下载教师。关键检查均显式异常，不只依赖assert。`summary/audit.json`是952对独立重放结果；`cache_and_history_audit.csv`逐对列缓存hash和历史D/G集合差异；`solver_audit.csv`保存H证书及失败状态；逐对/逐域/覆盖/成本表均附父图与pair ID。

[复现说明](REPRODUCE_zh.md) · [代码审查导航](REVIEW.md)。实际执行commit、固定配置、清单/权重hash、源文件hash与环境在`full952/provenance.json`和`version.json`。最终交付提交与实际运行计算逻辑差异以Git及delivery audit核验；可用 `git log -1 --format=%H -- reports/cross_domain_allocation_controls_v1/report.md` 解析包含本报告的交付提交。本轮执行代码提交之后只增加本结果目录，计算源文件不再变更。

![五方法的配准、正确点、覆盖与独立成本](controls_summary.png)

## 代表案例

按预声明条件选最小index：C/H分别改善、退化，以及所有方法SR相同且RMSE跨度<0.5px的无明显变化；未满足时明确记录，不看画面再挑样本。图仅用GT为实际预测点着色，不影响选择。

'''
for c in cases:
    if c['index'] is None:report+=f"- {c['label']}：无满足预声明条件的样本。\n\n"
    else:report+=f"![{c['label']} {c['pair_id']}](case_{c['label']}_{c['index']:04d}.png)\n\n"
(R/'report.md').write_text(report)
print('Saved evidence-led controls report')

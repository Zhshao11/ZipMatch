# Q/E/A code review 导航

基座最终交付31adcf7；上一轮实际执行d0ff92c，二者只有结果目录差异，计算源代码一致。本轮分支 `codex/cross-domain-allocation-strategies-v1`，实际完整执行 `c545b98ff4010e43b98c642cd7751db7b6d4ed98`。最终交付结果提交与实际执行提交分开；主表执行之后十方法计算源代码不变；最终交付另加可选Q_full模块/入口及3项测试，不被主脚本导入，不参与952或cost24。

## 新增文件及关键入口

1. `sglm/allocation_strategies.py`
   - `competition_statistics`：有效稀疏E的行/列log-softmax，屏蔽边不进入分母；熵、稳定互选、唯一最大支持和替代冲突统计。不接收GT或后端输出。
   - `solve_strategies`：复用原build_tables及规范M_d(k)，B/D0/G0/C精确回归；Q/E1派生binary64目标转无损整数，E2比例共同分母12、E3整数字典序。Q/E只改跨域价值，不重选固定k内边。
   - `vector_dp`：结构元组逐项求和后字典序，原域k向量作共同稳定并列；不加人工组合权重。
   - `anchor_explorer`：集合级确定性贪心，固定半数Anchor；Explorer根据当前实际点集更新新增双侧格、最近距离、域使用量。每步先检查剩余原图最大匹配容量可补K。只作可行性保护，不声称全局最优。
   - A轨迹和候选排除原因形成完整分区；最终剩余点区分final_endpoint_conflict和budget_full，不能遗漏。
2. `scripts/cross_domain_allocation_strategies.py`
   - 捕获现场B原bmm/K，核对原E/score/名单/父图/hash；没有改变生产B函数。
   - 选完全部方法并执行共同细定位及最终RANSAC，之后才进入GT评价。
   - 原B/D0/G0/C全部逐值回归；共有边源/目标/粗目标/有效性/score逐值相同。
   - 24对另剥离GT及后端对象，仅序列化合法选择输入重放。
   - cost24逐方法独立全链路，包含现场B及CPU候选传输；C成本调用原C入口，避免把其他策略计算摊入其成本。
3. `configs/cross_domain_allocation_strategies_v1.json`、`docs/CROSS_DOMAIN_ALLOCATION_STRATEGIES_zh.md`：公式、温度、比例、并列、坐标、失败和运行设置在正式952前固定。
4. `tests/test_allocation_strategies.py`：14项主策略新增反例（另3项可选Q_full测试），包括masked softmax/双侧竞争、空/单点、原C回归、结构目标、A贪心容量陷阱、动态覆盖增益、完整候选原因分区、GT接口隔离与默认关闭。

旧 `cross_domain_allocation.py`、H worker、生产B、训练保护、几何代码与所有历史报告均保持原文件。

## 结果审查

- `summary/per_pair_main.csv`：十方法的实际GT5、SR、RMSE、原分数及空间统计；失败保持总分母。
- `summary/per_domain_allocations.csv`：逐域名额、相对B/C变化、结构质量曲线、行列熵、q范围和有效边数。
- `summary/strategy_objectives.csv`：优化目标与原始分数分开，不能以目标更大宣称质量更好。
- `summary/A_selection_traces.csv.gz`、`A_excluded_edges.csv.gz`、`A_summary.csv`：逐步阶段、覆盖增益、距离、原分数损失、排除原因、容量避让及比例。
- `summary/stratified_results.csv`：域数/边数三等频组及原G0几何RMSE退化三等频组；边界公开，未据分组结果调方法。
- `summary/paired_comparisons.json`、`success_cross_tables.csv`：238父图cluster配对区间和逐对交叉表，保留方法配对；上层scene未知。
- `summary/audit.json`：从冻结原E/B输入重新选择所有十方法、A完整轨迹与共同几何重放；实际分析源码hash记录。

## 边界和风险

- Q/E1“最优”是记录下来的binary64派生目标最优，不是实数log符号最优；原始BF16分数从不重算。
- E1/E2/E3及A规则是本轮文字设计的明确操作化定义，无权重搜索；不能称为某论文直接复现，也不能把失败推广到整个结构方向。
- A使用原代表关联概率和原双向竞争信息作为Anchor输入是允许的前选择信息；没有将Q的全局分配或C/E目标与A组合。
- A是集合级可行贪心，容量避让不是GT回退；没有baseline替换或改变K。初始K不可行会显式停止，不删除该pair后继续报完整952。
- 可选Q_full已有独立模块/CLI及3项单测，未运行952/成本，不纳入主表；Geo仅工程预审未实现。原H有原生求解器风险，本轮不调用H、不新增求解器依赖。
- 一次952是重复使用诊断材料，不构成泛化/新颖性证明；点估计超过B须同时看配对区间、正确点覆盖与成本。
- 完成后停止，不自动训练或改变默认B。

可选审查：sglm/allocation_q_full.py、scripts/diagnose_q_full.py、tests/test_allocation_q_full.py；固定Q与Q_full的域内选择差异用反例明确验证，返回的成员score仍是原分数。

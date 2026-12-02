# Q/E/A 实验定版：输入、目标、并列与冻结边界

## 版本审计与复用方案

实际远端工作区起点干净，分支 `codex/cross-domain-allocation-controls-v1`，HEAD `31adcf7cadd5462d52474fa80dc575d1b466a70c`。本轮新建 `codex/cross-domain-allocation-strategies-v1`。上一轮实际执行 `d0ff92c0d61a703e789a45a0001988729fcda75c` 与最终交付31adcf7之间只增加结果目录，模型/选择器/实验入口计算代码没有变化。当前真实接口与上一轮契约一致。

复用原 B 描述子局部bmm、固定S2及有效E、原B入口K；复用 `build_tables`/`frontier_for_domain` 的规范M_d(k)、原Coordinates及原共同局部定位/仿射后端。只新增 `sglm/allocation_strategies.py`、`scripts/cross_domain_allocation_strategies.py`、对应配置、测试和本文档；不修改生产B、既有C/H或训练保护。

原B为2×2特征位置分区，每侧最多4成员，局部矩阵最多4×4；域是已接纳的支持域对。E唯一、域间端点独立由原prepare显式核验，若共享则停止，不把连通分量冒充域。原始成员score是冻结描述子的BF16 autocast点积，不混代表概率。输出始终传原score。

M_d(k)主目标原整数总分最优，同分按原成员边ID。所有固定域方法使用同一个M_d(k)；全局并列沿用上轮“按原域ID排序、k向量字典序更大”。D0/G0/C必须逐对复现上一轮集合和实际后端，不混用历史更早G的不同并列输出。

## Q：仅改变固定局部集合的跨域价值

tau固定 **0.042919810861349106**，等于冻结检查点 `exp(log_temperature).clamp(.02,.5)` 的FP32标量。原成员阶段无显式温度；这里按“优先复用”采用现成代表关联温度，**不是**原成员score曾经除以温度，也不是旧LocalCorrelation的温度。不搜索tau。

对每个域全部有效E_d的行、列分别稳定log-softmax，得到q_dual；缺边/无效边不进入分母。空行/列不贡献熵；单元素熵/归一化熵为0，1×1域q=0；全无效域没有非零k选项。Q只累计M_d(k)中的q，不用q重选域内匹配。每域记录原始/归一化行列熵、q范围、行列数和有效边数。

派生log/entropy在CPU binary64计算；将其实际IEEE值无损编码为2幂整数后做DP，不用epsilon。这里“最优”指记录下来的浮点派生值目标，不是对实数log的符号精确证明。原描述子、原边分数精度不变。可选Q_full以独立模块allocation_q_full.py和脚本diagnose_q_full.py提供：按q重构域内局部表再做全局K，始终返回原score；它是“改变域内选择+跨域分配”的复合诊断，只有3项独立单测，不运行952、不列入固定跨域公平主表。

## 三个互斥E目标：无组合权重

这些是本轮对文字设计的最小操作性定义，在看24/952质量之前固定，不宣称论文复现或唯一合理定义。

- **E1**：对每个非空行，以其有效候选数m归一化熵H/log(m)，m=1时为0；列同理。两侧各自先平均，再等份平均得到h_d。价值 `-k*h_d`，没有原score奖励或额外系数。取最大即最小歧义占用惩罚。
- **E2**：原score行/列argmax按小成员ID打破同分。价值为字典序二元组：`(M_d(k)内互选边数, 互选边数/k)`，k=0比例0。全局按两个量各自求和后字典序最大化。比例只在总互选数并列时比较，没有原score或GT。因为k≤4，比例项以共同分母12无损编码为整数，避免浮点或Fraction热循环；输出目标的比例仍单独记录为有理数。
- **E3**：先记录所选边是否为所在行的唯一原score最大、是否为列唯一最大。原支持数量曲线为 `(唯一行支持数, 唯一列支持数, 非冲突互选数, 冲突替代边数)`。优化用字典序 `(唯一行+唯一列支持数, 非冲突互选数, -冲突替代边数)`。源/目标同等计数，不加权。冲突替代指域内未选的候选边：与至少一个已选边共享端点且score不低于该选中边；按替代边ID去重。所选集合一对一，所以不会将所选边彼此当冲突。唯一行/列“支持”不是恒等的源/目标成员数k，而是唯一最大关系，否则容量指标会退化为常数。

E1、E2、E3各自独立做固定K全局DP，绝不相加或与C/Q混合。报告其优化目标、原始总分及后端结果为不同列，不能用结构目标上升证明匹配变好。

## A：集合级、可补足K的确定性贪心

A不是纯域重评分，不限制固定k时必须输出M_d(k)，也不声称一维DP或全局最优。它只在原E选择，源/目标仍一对一。

Anchor固定字典序：`(原稳定双向互选标志, q_dual, 原成员score, 代表关联概率, -源ID, -目标ID)`，取最大。没有不同量纲加权相加。A_anchor用K个Anchor名额。

A_anchor_explorer先用floor(K/2)个Anchor，余下K-floor(K/2)由Explorer选择。Explorer对**当前实际集合S**重新计算以下字典序增益：

1. 源/目标新增占用格数之和，及两侧最小新增标志；同格多个点只贡献一次。
2. 候选源到S源的最近距离平方、候选目标到S目标的最近距离平方二者的最小值，单位px²；初始空集合用0并在轨迹中距离填null。
3. 域尚未使用标志，再比较负的该域已有点数。
4. Anchor字典序，最后稳定成员ID。

覆盖网格沿用4×4实际粗坐标：clip(int(x/255*4),0,3)。距离和域使用量随每次接受边更新；这是新增信息奖励，不是总格数下界。只读推理Coordinates，禁用GT/后端修正坐标。

每次接受前核对：当前选择加这条边后，原剩余稀疏图的精确最大一对一容量仍足以补满K。容量由已检查独立的至多4×4域图计算，包含所有原有效边；不是用新评分扩边。会使K无法补足的边被明确记录为`would_block_fixed_K`，随后按固定优先级找下一条。当前S下不属于任何K补全的边，以后扩展S也不可能变合法，因此可永久排除。端点冲突记录为`endpoint_conflict`。

本配置Anchor没有额外置信阈值，B已证明K可行，因此floor(K/2)总可达到；无须基于质量改变比例。若总容量<K，显式报不可行，不静默减少K或换生产B掩盖。容量保留规则是预定义冲突回退；报告每次避让和原因，不事后改规则。K=0合法空集，K=1时A_anchor_explorer的Anchor为0、Explorer为1。

轨迹逐步记录阶段、成员/域ID、原score、Anchor key、新增双侧格、双侧最近距离、域之前数量、与当步剩余最高原score之差、接受后可补容量。逐边排除原因记录一次；保留最终原始总分相对G0损失。没有“所有候选新增/删除边强行一一配对”。

## 运行、失败与成本

先14项主策略新增单测（可选Q_full另3项），再固定24工程验收（不据效果选方法），冻结提交后正式952和单独cost24。所有新方法现场跑共同后端；B/D0/G0/C逐值核对上轮，共有成员边细定位输出逐值相同。先完成所有选边和几何，之后才读GT做本轮离线指标。24另将输入序列化为只含原E/B记录/坐标/配置的请求，移除GT及后端对象后重放选择完全一致。

失败样本不从分母删除。选择不满足硬约束时写blocking_failure并停止，不发布不完整952主结论；原几何失败照原协议计为SR失败。新Q/E/A不使用HiGHS，上一轮3对原生abort的H不在本轮主表；旧H代码/结果保留不改。

cost24逐方法独立运行，包含现场B以取得K、候选收集/CPU传输、局部枚举、竞争统计、分配或集合选择、原细定位、过滤和原最终几何；H不运行。排除磁盘/模型加载/合成warp、GT/回归审计/序列化。CUDA前后同步，固定3对预热、每方法24对各1次；RTX5090/BF16/batch1/Torch4线程。CPU派生目标binary64另标明。峰值allocated含常驻模型、状态快照与缓存，是带审计成本，不称部署收益。

## 可选Geo工程预审（不实现）

接口已有推理粗成员坐标，数量可能足够调用固定粗仿射；但它会引入新的候选共识、阈值与失败处理变量，并改变本轮机制比较。按“可选、不默认运行”边界，本轮只记录可行性，不实现Geo，不运行952、不混入主表。Q_full虽有独立诊断入口，也不运行952。

## 复现入口（zzvr）

```bash
cd /mnt/sda/zhushihao/ZipMatch
export PYTHONPATH=.
export OMP_NUM_THREADS=4
export CUDA_VISIBLE_DEVICES=GPU-cb2b0088-8405-6617-efa1-a749f688608a
PY=/mnt/sda/zhushihao/Semantically-Guided-Lightweight-Matching/.venv/bin/python
$PY -m pytest -q
$PY scripts/cross_domain_allocation_strategies.py check24 --output /tmp/allocation-strategies-check24-new
$PY scripts/cross_domain_allocation_strategies.py full952 --output /tmp/allocation-strategies-952-new
$PY scripts/cross_domain_allocation_strategies.py cost24 --output /tmp/allocation-strategies-cost24-new
```

目录须不存在，结果不覆盖历史。固定配置 `configs/cross_domain_allocation_strategies_v1.json`；不新增依赖。952是已反复使用诊断集；父图238组cluster配对bootstrap2000次，seed20261125；上层scene相关性未知。不得据本轮点估计宣称泛化、创新、稳定超越B或C是上限。完成后停止等待code review。

可选Q_full只读推理请求（keys严格为edges、baseline、coordinates、settings），不接受GT或评价字段：

```bash
PYTHONPATH=. $PY scripts/diagnose_q_full.py --request /path/to/gt-free-request.json --output /tmp/q-full-diagnostic-new.json
```

Q_full文件在主实验固定提交之后独立补齐，不被主脚本导入，没有影响主表或cost24；最终交付差异需单独注明，不能把可选诊断的版本当成主实验运行版本。

## 独立日志复核与图表

```bash
PYTHONPATH=. $PY reports/cross-domain-allocation-strategies-v1/summarize.py --root reports/cross-domain-allocation-strategies-v1 --output /tmp/allocation-strategies-summary-new
```

将新summary放到独立交付目录的summary子目录，运行plot.py及write_report.py。统计器从冻结原E、原B和原粗坐标重新求解所有策略及A轨迹，独立重放原RANSAC；不加载网络或权重、不读取GT参与选解。summary源码SHA记录在audit.json。输出逐对、逐域、目标值、轨迹/排除原因gzip、分层和父图配对区间。

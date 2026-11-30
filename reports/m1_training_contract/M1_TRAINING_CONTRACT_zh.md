# M1训练契约：语义学习、硬规则压缩与离线验收

基线 `e367cc9b71a97717d4d7331bb68bbdb1398c29db`。本轮只定版损失角色与配置/证据检查，不运行优化、过拟合、A/B/C或正式训练。上一轮停止报告保留为历史，不能将其中“保真无梯度是失败”的判定继续用于当前路线。

## 当前路线

1. **语义预测训练**：用明确的语义监督更新模态私有头与共享原型，学习每个原位置的分布。类监督CE和若干独立正则/对比组件已有实现；正式监督源、模式和配方未定。
2. **语义蒸馏训练**：外部教师/软分布作为训练目标。M1目前没有已审计的软标签蒸馏目标、teacher→student映射和配方；不能把历史T07/T08光学蒸馏代码直接称为当前双分支M1实现，也不在本轮临时添加KL或教师。
3. **硬规则语义压缩**：语义概率经detach传入CPU堆，以结构+接触边JS规则合并；代表是原冻结描述子均值再归一化。学习后的语义概率可能改变下一次硬分组，但分组与代表保真不向语义参数反传。
4. **可学习压缩选择**：以压缩/保真目标优化合并或成员选择，需要另行设计的梯度估计或策略；当前未实现。本轮不删除detach、不解冻描述子、不加入软分配/新投影。

保真、组内距离、代表方差、支持域覆盖和模块成本均为**离线验收指标**，允许没有梯度，不能放入optimizer目标列表。本路线不再以“代表保真没有语义梯度”判失败。训练前仍须检查实际训练损失有正确参数路径，且不能让JS/占用正则单独代替语义来源与已审计目标。

## 三种语义来源的实际能力

“来源模式”和“通道空间模式”不同：前者是precomputed/frozen_online/trainable_head，后者是explicit_classes/latent_topics/synthetic_test。不能靠文件名、K值或原型编号推断通道含义。

| 来源模式 | 实际实现与缺口 | 输入/通道含义 | 模态与监督 | 可训练参数 | mask | 成本 |
| --- | --- | --- | --- | --- | --- | --- |
| 外部预计算语义 | PrecomputedProvider已实现；核验SemanticOutput、空间/类别/版本、样本/模态/预处理/可选内容哈希。正式M1双侧缓存未选定 | 已生成的B×N×K概率/嵌入；类别须提供固定表/ignore/mapping，latent只能叫主题 | 两侧各自明确绑定并映射到共同空间；不能隐式共用单图cache。历史T07有光学弱伪标签，不能自动填成SAR标签 | 0，缓存自身仅推理/离线。若用来监督学生是另一条尚未定版蒸馏路线 | valid/available分别检查；语义缺失不伪装类别0；训练pair mask另给 | 离线生成成本另计；在线缓存读取/身份/内容核验、网格检查和CPU硬压缩/关联。不能把预计算模型成本隐藏成端到端加速 |
| 冻结在线语义模型 | 现有DualBranchProvider可显式eval+requires_grad_(False)调用；**没有已选定/加载并在目标域审计的正式语义权重，也没有专门保证父模块train时始终eval的冻结源封装**。当前只是底层调用/组合能力，不能宣称完整正式来源已交付 | 单图图像编码器或交互前特征；当前参考适配器为64通道粗特征。通道含义由实际权重和空间元数据定义 | 光学/SAR适用性须逐侧证明，共享原型不自动证明语义对齐；不得默认选新教师或迁移光学标签 | 该模式应为0；若允许参数更新便不再是冻结来源 | 同样独立valid/available；pair可靠性不由模型熵代替 | 每幅图支付在线语义forward、预处理/对齐/身份检查，再硬压缩；冻结省反传，不等于零前向成本 |
| 可训练语义头 | 私有光学/SAR Conv-GN双头+单一共享prototype bank已实现，可微类CE、条件JS、显式嵌入对比和可选batch正则已有组件；只有合成测试证据，正式trainer/监督配方未定 | 交互前B×64×32×32特征→B×1024×Ds→K通道。explicit需类别表，latent是无地物名称的学习主题 | 无OS人工语义GT；现有光学teacher资源不能自动成为双侧M1监督。可监督哪一侧、SAR来源、ignore/未知/背景映射均须显式选择 | 测试头10,552：optical5268、SAR5268、共享bank16；FeatureAdapter/压缩规则无参数。只训练有监督/目标定义的参数集合，不能因共享bank就宣称SAR监督成立 | class supervision mask、valid、available、ignore映射分别应用；配对mask独立证据 | 训练含冻结骨干前向、语义头前/反向；离线验收另支付CPU分组/聚合。推理只做前向，但无下游定位成本结论 |

正式配置 `configs/m1_training_contract.json` 保持source_mode=unselected、semantic_space=null、losses=[]、pair_js.enabled=false、researcher_approved=false。三份 `configs/m1_training_contract_examples/` 只是清晰选择项，example_only=true且不包含虚构教师/权重/类别/标签。配置校验可以区分“配置合法但研究选择未完成”和“配置本身矛盾”；请求训练时两者都不能启动。

`validate_contract()` 是配方元数据检查，不会加载数据/构建optimizer。即使单元fixture完整，它返回的readiness也不代表已有生产trainer或真实语义验证；当前production_training_allowed=false。`require_training_ready()` 对未选来源、缺监督、review-only示例及仅推理模式明确拒绝。M1尚未实现的teacher KL不能填入loss列表；错误space或把latent当有类名的地物类别会报错。

## 配对JS的正式约束

默认通过 `configured_paired_js(optical,sar)` 返回可反传零、count0、`disabled_not_validated`；没有pairs或mask占位物，不生成全1可靠性，不把关闭当已验证一致性。

启用需要同时满足：

- 两侧通道空间/K/顺序/类别或主题含义一致，且有独立的channel_alignment_evidence。仅“同一个原型库”是参数共享事实，不足以证明真实跨模态意义已对齐。
- 外部可审计的可靠对应来源：audited_correspondences或verified_control_points，记录source_id/version、证据SHA256；不是同坐标、同单元/组ID或仅合成几何映射。实际证据可靠性仍由研究者/数据审计保证，代码不会把填一段说明升级为物理GT认证。
- 明确原输入图像身份ImageBinding、两侧完整GridMetadata、坐标变换/插值或对应枚举说明、有效区域来源、mask生成规则。可靠mask必须boolean B×L，pairs为int64 B×L×2；可信位越界、落在无效/无available区域会报错。
- `PairSupport` 绑定当前实际pairs和mask哈希，防止声明后换对应或扩大mask；输出空间、grid或样本发生变化也拒绝。
- JS始终用dropout前consistency_probabilities。带dropout却无clean分布由SemanticOutput拒绝；没有dropout的合法缓存分布可以作为clean分布。元数据是训练loss层输入，单图provider不读取另一幅图或对应GT。

`paired_js()` 不再允许active mask绕过支持声明。`PairSupport.synthetic_fixture()` 只给单元测试显式合成证据，结果标记test_only；不能作为正式语义监督来源。原smoke入口仍标synthetic_test并明确注入fixture证据，本轮没有运行它的三步优化。

JS启用时也只能是辅助目标，不能仅用JS或JS+均匀/方差正则宣称训练配方已完整；一致性允许常量解。没有可靠对应来源时应继续关闭JS，**不是必须虚构配对才能先训练有独立类别监督的语义头**。

## 参数—损失—梯度路径

| 项目 | 角色 | 预期可更新参数 | 不应要求/不得更新 |
| --- | --- | --- | --- |
| optical masked class CE | 已实现训练组件，有有效label/mask才启用 | optical head + shared bank | 不能要求SAR head在单侧CE上有梯度；matcher/教师冻结 |
| SAR masked class CE | 同上 | SAR head + shared bank | 不伪造SAR标签；matcher/教师冻结 |
| bilateral CE | 两侧有效监督按已有规则平均 | 有效监督侧head + shared bank | 空侧不算训练证据 |
| paired JS | 条件辅助训练loss，默认关闭 | 两侧head + shared bank，clean分布可微 | 无可靠支持不能启用；不能单独保证对齐 |
| 显式embedding contrast | 已实现可选组件，需明确正负样本 | 两侧embedding heads | 当前直接用embedding，**不要求bank从这一项收到梯度**；假负风险保留 |
| batch占用正则 | 可选辅助，非语义证据 | 被观察侧head + shared bank | 不默认每图均匀、不单独充当正式训练目标 |
| embedding方差正则 | 可选辅助 | 被观察侧head | 不要求bank梯度；达到阈值可为零 |
| 代表保真/组内距离/分布保真/方差/覆盖 | 离线验收 | 无参数更新、无梯度要求 | 不能加到语义optimizer目标中，不解冻原描述子 |
| 硬组选择/CSR/锚点/均值聚合规则 | 固定算法 | 无压缩策略参数 | 未实现可学习选择，不声称loss回传穿过离散分组 |
| 匹配骨干/粗匹配/原精定位/RANSAC | 受保护 | 无更新 | 不绕过identity localize、不解冻、不改变阈值或预算 |

`audit_gradient_roles()` 按role审计：训练组件声明expected_prefixes，有有效监督时要求有有限计算图及相应参数连接；离线指标没有图允许通过，但NaN/Inf仍报告错误。零有效监督标skipped，不计有效训练组件；损失在最优点有连接但梯度恰为零，与缺计算图分开记录。受保护参数若requires_grad或已有.grad则失败。审计只用autograd.grad，不积累或更新参数，不创建optimizer。

先前的代表无梯度测试保留为**正常硬路径性质测试**，不再解释为训练失败。新版审计报告区分gradient_role_audit_passed和semantic_training_ready；当前前者可通过，后者因正式来源/通道/监督未选而保持false。先前e367报告不重写历史。

## 结构和下游边界

CompressionConfig仍4×4 cell：32×32粗格有64单元、每组最多16原成员；预算仍256/128，批内CSR尾部padding -1、每项末offset为实际成员数，真实原成员恰覆盖一次。压缩器、provider、网格/缓存绑定、matcher/identity桥和localize实现逐字节不改。代表/锚点/CSR/相关/ID做冻结e367四路径精确输出比较；identity下游比较走公开localize，非identity两侧都必须拒绝。

模块离线梯度测试可以直接测试语义loss与压缩模块，但不得据此绕过下游保护。正式匹配训练入口仍未开放，hard route只提供原v2代表关联。

## 本轮复现（没有优化步骤）

```bash
ssh zzvr
cd /mnt/sda/zhushihao/ZipMatch
export PY=/mnt/sda/zhushihao/Semantically-Guided-Lightweight-Matching/.venv/bin/python
export PYTHONPATH=.
export OMP_NUM_THREADS=4
"$PY" -m pytest -q tests/test_m1_training_contract.py
"$PY" -m pytest -q
"$PY" scripts/check_m1_training_contract.py --output runs/m1_contract_review_replay
"$PY" scripts/audit_m1_training.py --config configs/m1_loss_role_audit.json \
  --device cpu --output runs/m1_loss_roles_replay
```

check命令成功表示契约和输出回归通过，不表示正式训练启动。audit命令保留退出码2表示正式语义配方尚未选择；其JSON中gradient_role_audit_passed应为true，offline fidelity没有梯度不再是blocker。输出目录须不存在。本轮不运行semantic-smoke/optimizer/过拟合/A/B/C，旧权重/教师不加载训练，不生产伪标签。

## 正式启动前缺的决策

需要研究者选择并审计**正式语义来源与监督配方**：外部缓存或冻结在线模型只作推理，还是训练双头；类表/主题空间、每侧适用性、标签或蒸馏来源、有效mask、要训练的参数集合与loss权重。现有光学历史伪标签不能自动决定SAR路径。若另有可靠对应和通道对齐证据，可选择开启clean JS；否则保持关闭，并不阻止将来用已审计单图监督训练语义预测器。M1蒸馏正式loss和冻结在线源生命周期封装若被选中，须另补实现与验收。

当前能训练的是已有语义预测组件；不能训练的是硬规则的离散合并选择，也不能从离线保真反传来训练语义头。所有正式来源保持未选，不能宣称模块一已学会压缩。

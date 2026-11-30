# M1训练契约与损失角色：验收报告

基线 `e367cc9b71a97717d4d7331bb68bbdb1398c29db`；运行代码 `a1309ad2d705e060f839ee8733afb9a6c3bf8a77`；开发分支 `codex/m1-training-contract`。开始时工作区干净。没有运行正式训练、过拟合、A/B/C、合成优化冒烟或任何optimizer.step。

## 当前定版路线

学习语义预测（在有明确监督与配方后）→以detach概率执行固定硬规则分组→离线检验代表保真。保真没有梯度符合当前路线，不再构成审计失败。可学习压缩选择没有实现，也没有通过删除detach、解冻描述子或加入软分配来改变路线。

## 能训练什么

现有双模态私有语义头与共享原型（测试尺寸10,552参数）具有训练能力；明确类别/ignore/label mapping与有效监督后，可用已有masked class CE训练对应模态头+shared bank。外部可靠对应及通道对齐证据具备后，可用dropout前JS作为辅助；当前没有这类正式证据，JS显式关闭、尚未验证。已有显式嵌入对比与batch正则仅是可组合组件，不能被自动拼成正式方案。

外部预计算语义是已实现的身份绑定provider，数据本身0可训练参数；冻结在线来源有底层provider冻结/eval组合能力，但尚无选定可靠模型、目标域审计或完整冻结生命周期正式封装，不能作为已交付正式语义模型。可训练语义头本身已有实现，但M1软分布蒸馏loss和正式teacher→student配方尚未实现；历史光学教师不自动升级为SAR/双分支监督。详见M1_TRAINING_CONTRACT_zh.md三种来源完整输入/通道/模态/参数/mask/成本表。

## 不能训练什么

当前硬分组策略、成员选择和代表构建不作为可学习压缩选择训练；代表保真/组内距离/覆盖等只是离线指标。外部缓存与冻结在线源本身只有推理/离线评价，不能填入训练loss假装有可更新参数。定位、描述子、粗/精匹配、教师及几何求解保持保护，未开放非identity定位/匹配训练，不能直接调用底层local绕过公开localize。

## 参数—损失—梯度角色

| 项目 | 角色与预期参数 |
| --- | --- |
| optical/SAR类CE | 仅有效监督侧head+shared bank；不要求单侧CE更新另一侧head |
| 配对JS | 有可靠支持才启用，clean分布→两侧head+shared bank；目前关闭/尚未验证 |
| embedding contrast | 显式正负样本→两侧embedding head；不要求bank梯度 |
| batch占用/方差 | 可选辅助；占用可到head+bank，方差到head；不是语义证据 |
| 代表/分布保真与结构统计 | 离线指标，无梯度允许通过；非有限值仍报错 |
| matcher/教师/定位 | 无更新；若受保护参数可训练或已有梯度则失败 |

训练损失必须显式声明expected_prefixes，有有效监督时检查有限计算图及预期参数连接。空监督标skipped，不算有效训练；有连接但在最优点为零的梯度与断图分开记录。此为角色与路径审计，不是有语义质量的证明。

## JS对应证据契约

启用需PairSupport记录来源ID/版本/证据SHA、两侧通道对齐说明、坐标变换、有效区域、mask规则、实际pair与mask哈希及两侧ImageBinding/GridMetadata。没有支持声明时，active paired_js明确报错；同坐标、同单元号、同组号或仅几何映射不是允许的来源。绑定后修改pair、扩大mask、换图像/空间或选中无效语义区域均拒绝。所有JS仍使用dropout前分布。

configured_paired_js默认关闭，不接收隐藏pair数据，不创建全1或同坐标占位mask，返回count0与disabled_not_validated。测试中的全1 mask只用于明确synthetic_fixture证据，不是真实图像可靠性；元数据记录不自动证明真实物理对应，真实证据仍需审计。JS不能独自承担正式语义训练；无可靠支持时可保持关闭，并不要求为了启动单图监督而伪造配对。

## 验收结果

全仓279通过、1个历史可选教师测试跳过、0失败；本轮新增24个契约测试实例。没有运行优化步骤；已有旧smoke脚本只补充synthetic证据标注，本轮没有执行该脚本的优化模式。

冻结e367包在独立临时目录加载比较，identity/uniform/structure/semantic四路径的代表特征/锚点/mask/CSR、正反向logits/相关、关联整数ID/分数全部精确一致（atol=rtol=0）。identity精确点比较走公开localize；非identity旧/新都拒绝。压缩器、provider、grid、pipeline、原matcher/identity桥的生产源码逐字节不变，4×4单元/最大16成员/预算256与128/CSR/图像绑定契约保持。

单batch角色审计：gradient_role_audit_passed=true，离线保真requires_grad=false被正确接受；JS关闭、未生成真实pair；全部参数与matcher buffers哈希不变、没有受保护梯度；semantic_training_ready=false。正式阻塞只有来源/空间未选择，不再包括NO_GRADIENT_FROM_REPRESENTATIVE_FIDELITY。审计命令退出码2仅表示正式配方未选择，并非梯度审计失败。

## 选择项和未决事项

configs/m1_training_contract.json保留unselected/null/空loss；三份review-only配置分别列precomputed、frozen_online、trainable_head，无虚构教师/权重/标签，均被训练请求拒绝。正式启动还缺研究者选定并审计“语义来源、通道意义与监督配方”：每侧适用性、标签/ignore/映射和mask、训练参数集合与loss权重。若选蒸馏或冻结在线正式源，需补对应未完成实现/权重验证。JS是可关闭的可选辅助，不是当前必须补造的数据。

## 交付与复现

完整训练契约、来源比较表、参数—损失表和命令见M1_TRAINING_CONTRACT_zh.md；配置/三个示例、角色审计JSON、冻结四路径回归和测试日志随本目录提供。代码为sglm/m1/training_contract.py、增强的losses.py、修正audit_m1_training.py、check_m1_training_contract.py及测试；没有改变压缩算法、模型参数或旧结果。

本轮只定版契约，不宣称模块一学会压缩；后续在正式来源/监督方案确定后再讨论有界语义预测训练。

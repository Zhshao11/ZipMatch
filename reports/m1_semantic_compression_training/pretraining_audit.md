# 训练前短审计：c4dca1c

当前基座为 `codex/m1-contract-fixes` / `c4dca1c5ce505a3e764a296e73b2930424233a37`，开始时工作区干净。审计分支为 `codex/m1-training-preflight`。已读取用户指定的完整报告、接口说明，以及当前模块一、数据、loss、identity训练桥和定位实现。

| 核对项 | 实际契约 |
| --- | --- |
| 输入 | 光学B×3×256×256、SAR B×1×256×256；交互前粗特征B×64×32×32；原匹配描述子B×1024×32；细特征B×16×128×128 |
| `(4,4)` | 每个空间单元的格子尺寸，32×32网格产生8×8=64个空间单元；不是4×4个单元。每个连通组不跨单元，最多16原成员；不是每单元固定一个代表 |
| 预算 | 当前配置光学256、SAR128；全图合法邻接竞争预算，每单元代表数可不同；预算下界按单元内有效连通分量之和 |
| 代表 | B×M_side×32；组内原始匹配描述子均值再L2归一化，近零按现有回退；锚点B×M_side×2只是成员坐标摘要 |
| CSR/长度 | indices B×M_capacity、offsets B×(R_side+1)，batch内原索引；offsets末项是该样本实际有效成员总数，未使用尾部-1。压缩组均非空且有效，group_sizes B×R_side。代表ID与成员ID、锚点分离 |
| 语义输出 | B×1024×K概率、B×1024×Ds嵌入；当前测试K4/Ds4、hidden8/GN2；valid/available分离，几何监督mask另行显式传入 |
| dropout前分布 | `paired_js`使用consistency_probabilities；带dropout标记却没有clean分布拒绝。单图provider不读取对方输入 |
| 已有可训练参数 | 两个独立语义头和同一个原型库，共10,552参数；压缩器本身没有参数；FeatureAdapter无参数 |
| 必须冻结 | 完整matcher 37,219参数，含骨干、描述子、粗温度/no-match、原精定位；所有BN统计eval。旧教师也不解冻或加载训练 |
| 定位调用 | ModuleOneMatcher.localize→RepresentationMatcher.localize→IdentityLocalizer→原local头；非identity在require_identity处报错，压缩代表不会自动进入最终定位。identity监督桥仍先检查原生identity，再调用model.localize，禁止绕过 |
| 缓存身份 | 有序sample_ids、modality、preprocessing_id及可选实际输入SHA256；预计算双侧隐式共用单图cache拒绝。共享可学习provider是共享原型/私有双头，不是共享单图cache |

报告和代码对4×4、CSR、clean JS及保护边界没有发现不一致。**但它们明确记录的是不可微CPU参考分组及独立语义loss，不是已定义完毕的可训练语义压缩目标。**

## 训练前阻塞

1. 语义概率在 `sglm/m1/compression.py` 的分组入口执行 `detach().double().cpu().numpy()`；CPU堆产生整数成员集合。代表只依赖原匹配描述子，而matcher冻结。任何仅由当前代表/原成员计算的保真指标均无法把梯度传到语义头/原型。index_add对原描述子可微不等于对语义分组可微；不能为了产生梯度解冻受保护的描述子骨干、加直通估计/软分组/新投影头或偷偷换loss。
2. `sglm/m1/losses.py` 包含类监督、外部可靠配对JS、显式对比和可选占用/方差正则，**没有代表特征保真loss或离散分组训练估计器**。用户要求遵循既有设计、禁止临时拼新目标，当前不能自行补成正式配方。
3. `formal_semantic_mode=null`。现有OS配对数据没有人工语义GT，数据loader不提供语义label/available监督或可靠共同可见pair mask；其A_forward为合成扰动GT，不是可靠语义配对证明。本轮不能把原图配准假设/几何映射全体当可靠mask。
4. 查到历史T07/T08教师及缓存：冻结光学教师和7912张train光学弱伪标签，有abstention/Ignore及固定哈希；它是单侧历史空间，没有本轮授权的SAR语义来源或可靠双侧配对mask，也没有当前ImageBinding格式。它存在不等于不存在任何语义资源，但不能默认选用它、将光学标签迁移成SAR GT或把它冒充本轮双分支已审计监督。
5. A/B/C的小样本数、种子集合、训练步数及loss权重尚未在现有正式配置中固定；更根本的是上述可训练目标与监督缺失，不能先扫超参绕过。

下一步只做**无优化器、零参数更新**的单batch图依赖/保护审计，记录实际形状、完整参数清单、身份/组/CSR与初始化保真统计。预期压缩保真梯度门禁失败后，按用户第5/8节停止；不执行小样本过拟合、A/B/C训练或完整训练，不据此判断语义方法无效。

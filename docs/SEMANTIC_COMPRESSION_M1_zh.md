# 模块一：双分支语义接口与固定预算局部集合压缩

日期：2026-11-30。基座核对为 `codex/representation-pipeline-v2`、`3a950243ace39094b974302693f55442ed1e3c90`，开始时工作区干净。开发分支 `codex/semantic-compression-m1`；原v1/v2文件、权重、划分和结果保持不变。本轮增加 `sglm/m1/`，模块默认关闭，无新增依赖、下载、教师、新数据集或正式训练。

## 结论范围与停止点

本轮是可运行参考实现与正确性/开销验收。显式类别还是潜在主题、标签体系和可靠语义权重均未决定。`configs/m1_contract_fixes_smoke.json` 的 `formal_semantic_mode=null`；唯一运行配置明确标为 `synthetic_test`、随机初始化。显式类别loss测试中的 `test_label_*` 是合成标签名，不是地物分类体系。

压缩结果只进入原v2代表关联，不产生最终精确点对。不替换互选解码，不修改定位与训练保护；没有模块二、三。没有共同多成员定位器时，本轮不报告新压缩路径正式SR，也不拟合锚点仿射，不宣称端到端配准加速。

## 文件和数据流

| 新文件 | 职责 |
| --- | --- |
| `sglm/m1/grid.py` | 图像有效区域传播、网格元数据、精确面积coverage、特征网格适配 |
| `sglm/m1/semantic.py` | 单图provider、独立双头、单一共享原型、SemanticOutput/语义空间与预计算检查 |
| `sglm/m1/losses.py` | 独立语义监督、外部可靠配对JS、显式负样本对比及可选batch正则 |
| `sglm/m1/compression.py` | 四条路径、CPU确定性堆合并、预算检查、v2 CSR及统一聚合 |
| `sglm/m1/pipeline.py` | opt-in包装器，默认冻结/eval匹配器，复用v2关联与定位保护 |
| `sglm/m1/diagnostics.py` | 语义统计、单元内空间打乱、可选离线成员支持域召回 |
| `tests/test_semantic_compression_m1.py` | 内容/行为/梯度/代价/覆盖/保护等测试 |
| `scripts/semantic_compression_m1.py` | 有界合成训练冒烟及按路径/来源的新进程开销诊断 |
| `configs/m1_contract_fixes_smoke.json` | 测试用途/种子/冻结哈希/小头尺寸/预算/诊断口径 |

```text
每幅图独立：原图有效范围/显式nodata mask -> 同步crop/resize/pad -> 匹配网格coverage
交互前backbone粗特征 -> FeatureAdapter -> 模态私有Conv/GN头
 -> 同一PrototypeBank -> SemanticOutput
原匹配描述子 + 坐标元数据 + 网格validity + 本图SemanticOutput
 -> LocalCompressor -> 原v2 Representation/SupportLayout
两侧Representation -> 原v2 correlate_representations / associate_representatives
 -> 非identity localize / matching training继续显式拒绝
```

单图provider和分组器不接收对方图像、对方语义、仿射/单应GT或对应点。跨模态监督仅在独立loss函数中出现。新包装器取 `matcher.encode` 的光学/SAR coarse特征（64通道、关联前），不读取跨图相关结果。matcher所有参数默认 `requires_grad=False`，即使包装器train，匹配器仍eval，原BN统计不更新。

## 有效区域与网格

三类mask严格分开：`valid_mask` 是原图真实有效区域；`available_mask` 表示该有效网格位置有合法可用语义；`pair_supervision_mask` 仅用于语义训练的外部可靠配对。不从SAR暗度、语义置信度或配对GT推断有效区/共同可见。

`prepare_validity(image, provided_mask=None, crop_xy, crop_hw, resized_hw, padding_ltrb)`：未给mask时原图范围全部有效，包括零值SAR；显式nodata应由调用者转换成boolean mask传入。函数仅传播mask，调用者必须对图像应用同一变换。裁剪严格检查边界，resize传播用bilinear/align_corners=False，padding coverage为0，默认以coverage>.999得到图像valid mask，并保留传播coverage。

`GridMetadata` 保存image/feature/original尺寸(H,W)、crop(x,y)/尺寸、resize尺寸、padding(L,T,R,B)及像素中心约定。零起点像素中心、点顺序(x,y)、`image_xy=(feature_xy+.5)*image_wh/feature_wh-.5`；stride可以非整数/非方形，不能仅凭reshape猜测对应。`align_validity` 计算原像素面积区间与目标格面积区间的精确交叠加权，得到每格coverage；规则显式为 `coverage_threshold`（严格 > threshold，默认.999）或 `any`（>0）。256→32与旧8×8 avgpool>.999完全一致，非整除边缘仍用真实面积交叠。

新语义头支持任意声明的feature grid。`FeatureAdapter` 仅允许同一预处理图像坐标框架内的bilinear网格对齐；不同crop/resize/pad框架必须外部提供明确转换，不自动猜测。当前复用的匹配骨干仍只承诺原256输入；通用网格测试不等于放宽骨干输入限制。

## SemanticOutput与provider契约

| 字段 | 形状/含义 |
| --- | --- |
| probabilities | B×N×K；有效且available位置有限非负、行和1（atol1e-5，rtol0） |
| embeddings | B×N×Ds，有限；可学习provider输出L2归一化嵌入 |
| available_mask / valid_mask | 各B×N bool；available必须是valid的子集 |
| uncertainty | 可选B×N；本实现给归一化熵，是未校准不确定性代理，不是错误率 |
| quality | 可选B×N [0,1]；必须声明来源/是否校准，当前不用于合并加权 |
| grid_metadata | 完整空间框架和网格，不只检查N |
| semantic_space_metadata | mode/K、空间ID与版本、初始化/checkpoint身份；显式类别额外给class_names/ignore/标签映射 |

无效或不可用位置概率必须为零，不能默认为类别0；available位置的NaN/Inf/负概率/错误K或归一化直接报错。`boundaries()` 从四邻接概率分布派生JS/log2和对应可用边mask，不新增学习边界头。低熵、max probability在统计中只标代理量。

`DualBranchProvider.forward_single(modality,feature,input_grid,validity,*,binding=None)`：两套独立Conv3×3+GroupNorm+GELU、Conv3×3+GroupNorm+GELU、Conv1×1投影。GroupNorm无共享running统计，head参数不重叠。FeatureAdapter独立包装来源，未来可替换。隐藏通道/Ds/GN组数可配，不硬编码网格。测试配置输入64、hidden8、Ds4、groups2，实际参数量见报告。

两头共同调用**同一个** `prototype_bank`，头内不持有副本。按归一化embedding与归一化prototype的余弦/正温度softmax分配。默认温度.1；近零向量用epsilon=1e-8，零embedding或全部原型近零时位置标不可用并输出零概率，避免伪装可信主题。随机参考头不等于已有可靠语义能力。

显式类别模式必须提供K个不同类别名、ignore原始值和覆盖全部类别的raw→class映射；原型ID与类ID固定。潜在主题模式禁止地物类别名，不把主题编号解释为道路/建筑等；可显式启用训练期原型dropout，保留至少一个原型，且不强制每幅图使用全部主题。两侧可以独立随机屏蔽，但provider同时返回可微的dropout前 `consistency_probabilities`；`paired_js`明确使用此未屏蔽分布，绝不把随机keep差异作为一致性监督。输出标记 `prototype_dropout_applied`，缺少未屏蔽分布时拒绝。单图接口不读取对方图像，也不在推理层同步随机数。正式配置必须显式选mode；测试配置不会隐含批准latent方案。

checkpoint带完整semantic space和架构extra state，provider独立load前检查类别/空间/初始化版本，不兼容直接拒绝。共享原型在state_dict/optimizer只登记一次；新包装器即使收到同一provider作为sar_provider，也不重复注册。

`PrecomputedProvider` 必须绑定单幅图SemanticOutput及 `ImageBinding(sample_ids, modality, preprocessing_id, input_sha256=())`。sample_ids按batch顺序；preprocessing_id覆盖完整预处理配方/辐射处理及版本，空间变换另由完整grid核对。读取缓存必须显式提供预期binding，逐项匹配样本、模态、配方、可选内容哈希、space（类别/版本/checkpoint）、完整grid和valid mask。包装器禁止两侧隐式复用同一单图缓存，需显式sar_provider；共享可学习provider仍可用。哈希约定为实际预处理CxHxW张量的dtype/shape和连续CPU字节的SHA256，可用image_content_hashes计算；包装器在启用哈希时核验实际图像，含额外GPU→CPU成本。无哈希时依赖调用者提供真实ID，不能把元数据匹配称作内容认证；旧无身份缓存应重新导出，不能静默接受。`SyntheticProvider` 仅接受synthetic_test，用于测试。没有自动下载或默认加载不存在的预训练权重。

## 独立语义loss

每项返回 `LossResult(value,count,statistics)`，count=0说明没有有效监督，不能报告为有效训练。空监督返回与语义输出图相连的可反传有限零值。以下组件不调用旧匹配loss、不移除identity保护：

- 双侧masked class CE：只在valid&available&显式supervision mask&非ignore位置计数，raw标签必须在声明映射；按有效模态平均，空侧不作为训练证据。
- 配对分布一致性：对称JS，自然对数。调用者必须给B×L×2的原位置ID和显式可靠配对mask；几何映射本身不构成可靠性标签。仅在两侧valid&available且可靠时施加。
- 嵌入对比：显式optical anchor/SAR positive及B×L×T SAR negative IDs/negative mask，InfoNCE温度正；没有合法负样本的anchor跳过，不偷偷换目标、不自动引入batch负样本。外部负样本仍可能是假负，需后续审计。
- 可选batch占用正则：对整batch可用位置均值分布施加KL至均匀；可选嵌入方差下界。不默认按每张图强迫均匀，统计与loss均可独立关闭。一致性存在常量解，均匀/方差/loss下降不证明语义对齐。

仅运行少量合成样本优化步，检查两头/共享bank实际非零有限梯度与checkpoint重放。合成类别/配对/负样本不是现有OS标签。正式防塌缩目标与loss权重未决定。

## 压缩算法与预算

`CompressionConfig(mode,budget,cell_hw,lambda_sem,uniform_block_hw,...)` 显式定义路径；cell_hw表示每个空间单元的最大格子(H,W)，不是单元数。本轮32×32粗格、cell_hw=4×4，故为8×8共64个单元，每个组最多16成员；optical预算256、SAR预算128，用于检验两侧不同数量。参考256/256同样可配置。边缘单元在非整除尺寸下裁剪。

压缩路径从每个有效位置单点组开始，仅在同一空间单元内、有效位置四邻接接触的两组间合并。图像各自独立。预算可行区间为单元内连通分量数之和<=M<=有效位置数；错误列出这三个数，不跨无效区补连接、不靠空组凑数、不重复成员、不静默修改预算。全图合法组对竞争一个预算，不强制每单元等额。

为结构代价单独生成detach/L2归一化的度量副本，不原地改缓存。设mu为该副本的组均值：

```text
Delta = |A||B|/(|A|+|B|) * ||mu_A-mu_B||²
C_feat = Delta / (4 * actual_cell_capacity)
C_sem  = mean_contact_edges(JS(P_i,P_j)/log(2))
C      = C_feat + lambda_sem * C_sem
```

actual_cell_capacity为当前单元的真实最大位置数，边缘裁剪后按实际大小；不依赖GT、另一幅图或语义质量。JS自然对数、零概率稳定处理，直接用合法软分布，不用未经校准熵压低语义作用。语义缺失/错位/非法明确失败，不回退structure。外部quality weighting首版明确不支持且启用即报错；统计记录未启用，避免混入未说明权重。

每次从CPU heap选最小代价，合并后更新人数/均值/邻接和全部接触边累计量。只缓存接触边JS总和/边数，不把整组均值语义替代接触边定义。tie-break按两组最小原成员ID的字典序，旧版本heap entry丢弃；最终按组最小ID排序，组内成员递增。记录候选版本和被接受代价的min/median/P90/max、每步三项代价，以及高JS接触边被合并次数。语义是软惩罚，固定预算可迫使跨语义边界，不能宣称永不跨界。

这是明确的CPU float64堆参考实现。GPU输入会执行detach/度量副本、GPU→CPU传输与同步；分组本身不对语义概率求导。相同传入CPU float64数组和实现保证分组可复现；不同设备上游浮点近似差异可能改变近似并列代价的顺序，不承诺跨设备逐位一致分组。合并选择不涉及pair GT。

## 代表生成与路径对照

uniform/structure/semantic统一聚合：**原始**匹配描述子组均值后L2归一化；不能用归一化度量副本替代原始特征均值。均值范数<=epsilon时选组内最小索引且范数有效的成员；全组都近零则输出有限零向量，保留有效组与明确诊断。锚点为成员图像坐标均值，仅是摘要，不是最终匹配点。

返回原v2 `Representation`，其中original_feature_reference指向原缓存，支持域为现有 `SupportLayout`。补充 `CompressionResult.group_sizes/statistics`，不另造平行表示类型。各batch项有效成员数可不同：indices宽为batch最大有效成员数，未用尾部-1；offsets末项为每项实际成员长度，所有M个代表均非空有效。这复用了已有v2 padded CSR契约，不修改旧对象。

- identity：直接复用v2 IdentityBuilder，不运行语义；预算是原N槽，原无效槽mask语义保持旧行为，不能把它与“压缩路径M个有效代表”混淆。
- uniform：固定矩形块，要求全有效grid、块不跨cell，实际块数恰好等于预算。不支持的mask/预算显式报错，不自适应凑数。
- structure：上述贪心合并，仅结构项。
- semantic：同一合并器加lambda_sem语义项，valid位置全部必须available。lambda=0与structure分组/聚合一致。

关联调用原v2唯一的 `bmm(M_o,D)×(D,M_s)`，不先计算N_o×N_s再切片，返回整数代表ID、原阈值/单候选/互选。单候选及互选可能限制支持域召回，不能将损失全部归因于压缩器。非identity继续被现有localize和identity loss拒绝，不创造代表中心定位器。

## 诊断边界与命令

语义统计包括hard主题占用、均值分布/熵、逐位置熵、有效主题数exp(H)、embedding variance、max概率代理；全部不标作正确率。提供单元内空间打乱（保持有效/available空间）及lambda=0诊断。同时置换原型列保持JS不变，测试证明它不是破坏语义的有效消融。

可选 `offline_support_recall` 只接受外部固定原成员真对应及显式分母mask，在候选生成结束后统计支持域命中、两侧有效成员空间覆盖、候选边数和sum(|S_a|*|S_b|)。后者是潜在成员比较量，**不是**执行过的局部定位FLOPs。不同方法只有候选/成员预算可比才可解释召回优劣。本轮未用此工具产生新数据精度结论。

```bash
ssh zzvr
cd /mnt/sda/zhushihao/ZipMatch
export PY=/mnt/sda/zhushihao/Semantically-Guided-Lightweight-Matching/.venv/bin/python
export PYTHONPATH=.
export OMP_NUM_THREADS=4
"$PY" -m pytest -q tests/test_semantic_compression_m1.py
"$PY" -m pytest -q

# 复用原v2零容差24对回归，不改协议/容差
CUDA_VISIBLE_DEVICES=4 "$PY" scripts/representation_pipeline_v2.py check \
  --output runs/m1_replay_v2_check24

export GPU=GPU-cb2b0088-8405-6617-efa1-a749f688608a
export CUDA_VISIBLE_DEVICES="$GPU"
"$PY" scripts/semantic_compression_m1.py semantic-smoke --gpu-uuid "$GPU" \
  --output runs/m1_replay_synthetic_gradients

# 每个path/source单独进程，不存在输出目录才可运行
"$PY" scripts/semantic_compression_m1.py benchmark --gpu-uuid "$GPU" \
  --path semantic --source precomputed --output runs/m1_replay_semantic_precomputed
"$PY" scripts/semantic_compression_m1.py benchmark --gpu-uuid "$GPU" \
  --path semantic --source online --output runs/m1_replay_semantic_online
# path: identity/uniform/structure/semantic；source: precomputed/online
```

离线/合成semantic成本与在线随机双头成本分开。测试只用原去重训练清单前2对原始图像，默认原图范围有效，不warp SAR，不从几何GT产生推理mask；文件SHA保留。每图预热1、重复3、FP32、batch1、Torch线程4，GPU卡独占检查。缓存边界是原匹配特征+预计算合成概率至压缩/关联；在线边界CPU uint8至预处理/H2D/冻结骨干/按需双头/压缩/关联解码。两者都不含模型加载/磁盘/精定位/几何，不可与v2完整配准时延直接拼表。

另做一次带同步的阶段诊断，分别记录语义提取/lookup、CPU分组、CSR、聚合、关联及解码；不可累加阶段中位数当总时间。CPU堆和CUDA→CPU同步全部披露；峰值allocated含常驻模型、缓存原特征/输入/可选语义与工作区，reserved另存，不当成纯压缩算子内存。随机初始化线上输出只支持实现开销结论，不支持语义质量结论。

## 未决研究问题

显式类别还是潜在主题；标签来源/类别体系；实际预训练及数据需求；跨模态可靠监督区域如何获得；正式防塌缩目标与权重；语义质量/边界在目标域如何审计；正式训练预算；共同多成员定位后端。以上均未由本轮测试替代决策。本轮完成验收后停止。

## 三项接口修正记录

当前默认4×4 cell与旧44a1dbb版本的8×8不等价：前者32×32粗格有64单元/最大16成员，后者16单元/最大64成员，结构归一化分母也相差4倍；同lambda不能当等效设置。旧8×8配置 `configs/semantic_compression_m1_smoke.json` 和 `reports/semantic_compression_m1/` 原样保留；新默认配置 `configs/m1_contract_fixes_smoke.json`，修正验收另存 `reports/m1_contract_fixes/`，不得混表比较为算法加速。

预计算示例：先分别创建optical/SAR的ImageBinding，再以 `replace(output, image_binding=binding)` 标记缓存生成时的身份；两侧分别构造PrecomputedProvider，在 `ModuleOneMatcher.forward(..., image_bindings=(optical_binding,sar_binding))` 明确给出本次请求身份。生成端与请求端应各自从真实样本/变换元数据确定身份，不要为通过检查把缓存上的ID照抄给请求；可选内容哈希用于发现同ID但内容已改变的情况。

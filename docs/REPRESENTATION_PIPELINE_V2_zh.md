# 表示匹配接口修正 v2（进入模块一前）

本轮修复接口，不实现或训练语义压缩器。冻结参照为 `b5d91edf413d4304247a8b675316facbbf775633`；`sglm/identity.py`、旧 `b0_loss`、v1配置/脚本/结果保留不变。新入口在 `sglm/representation_matching.py`，专用配置 `configs/representation_pipeline_v2.json`，结果另存 `reports/representation_pipeline_v2/`。

## 关联计算已由表示接管

```text
原特征缓存
 -> 每侧 RepresentationBuilder
 -> correlate_representations(optical_representation, sar_representation, temperature, no_match)
      bmm(representative_features_O, representative_features_S.transpose(1,2))
 -> associate_representatives(): 直接从相关矩阵行列得到代表整数ID
 -> 按ID访问anchors/支持域 -> model.localize() -> 原LocalCorrelation
 -> 原过滤与仿射RANSAC
```

关联器不读取 `original_feature_reference.descriptors` 计算相关；该引用只保留原始成员与定位缓存。identity代表特征仍是原描述子的同一tensor对象，不复制、不重新归一化，描述子构造策略将来须自己明确归一化规则。当前只有identity构造器。

若两侧预算为R_O、R_S，相关矩阵为 `B×R_O×R_S`，正向logits为 `B×R_O×(R_S+1)`，反向为 `B×R_S×(R_O+1)`。正向no-match列ID为R_S，反向为R_O；互选竞争范围按各侧真实代表数量定义，沿用原温度、no-match分数、阈值和互选规则。无任何1024常量参与新关联器。1024只出现在当前identity配置和明确限制的旧协议监督桥中。

代表ID是该侧固定槽位的row-major整数编号，与锚点坐标、原成员ID各自独立。关联器直接输出ID、分数、mask和关联ID，不经过旧 `coarse_matches()`，不通过坐标反推ID。预测的粗目标也从目标代表锚点按ID读取。任意非格点锚点、两侧不同预算的可关联性都有合成fixture测试；这些fixture不是生产压缩方法。

`RepresentationMatcher` 可注入共享 `representation_builder`，或另给 `sar_representation_builder`，同时显式声明 `representative_budgets=(R_O,R_S)`。形状不符即报错；更换构造器会改变实际bmm输入和矩阵大小，不再旁路回原描述子。完整预测当前仍要求identity成员映射，否则原基础定位器明确报错。

## 固定预算与成员长度契约

第一版使用**每侧固定预算、批内等长**，两侧预算可不同。本轮运行固定 `(1024,1024)`，没有批准/实现新的压缩预算。

| 字段 | 契约 |
| --- | --- |
| representative_features | B×R_side×D；同侧所有batch项使用相同R_side |
| representative_anchors | B×R_side×2，输入图像像素中心(x,y)，不用于编码代表ID |
| representative_valid_mask | B×R_side；失效/空预算槽保留稳定ID，mask=false，不在batch内删行 |
| support.indices | B×M_capacity；只允许batch内原成员ID，未使用尾部填-1 |
| support.offsets | B×(R_side+1)；每行首项0、单调、末项为本batch项的有效成员长度，允许各行不同且<=M_capacity |
| original_feature_reference | 原粗描述子、细特征及粗/细坐标元数据的引用 |

有效代表不得有空支持域；无效代表可以为空或保留原无效位置的成员。identity无效位置保留单成员槽，以维持原布局。成员数不同不等于代表预算可动态变化。当前不支持ragged代表列表、不按batch有效数压紧代表、不构造R×N成员矩阵。

CSR通过 `SupportLayout.checked()` 在构造边界做完整合法性验证并认证。一般CSR应在 `torch.inference_mode(False)` 下构造静态索引，以保留PyTorch版本计数器；identity构造器自动处理，首次构造后按batch/设备/尺寸缓存索引和锚点。后续各图的描述子与mask仍逐图更新，没有缓存图像内容或跨图特征。

CSR张量身份和version在正常路径检查；认证后若原地改动，立即报错，必须重新构造认证布局。禁止通过`.data`等绕过版本计数的方式修改认证静态元数据。不可变dataclass防止字段替换；张量内容仍遵守上述约定。锚点与动态特征不被当作ID或静态成员认证依据。

## 严格模式与正常模式

`check_mode='strict'`：每次前向对两侧完整验证CSR、有效代表非空、特征/锚点有限性；定位对当前关联ID做同步范围检查。整批CSR检查在关联入口各做一次，不随逐batch定位重复。

`check_mode='normal'`：静态CSR完整检查前移到构造时，常规前向只做形状、dtype、device、预算、batch、认证版本检查；非空支持域和定位ID范围保留设备侧异步断言，不用Python `bool(tensor)` 或 `torch.equal` 读取GPU内容。动态特征有限性扫描留给strict模式。索引的基础检查没有被静默移除。

定位不再逐样本重扫整批CSR。它检查已认证的identity资格，按代表ID读取锚点，调用原局部头。多成员、重新排序的单成员或非identity成员映射均明确拒绝；不能因为锚点存在就退化为中心定位。

正常模式仍会保留旧算法固有的布尔筛选、局部窗口采样及几何CPU拷贝，不声称完全没有同步。新增热路径测试在缓存后禁止调用完整CSR验证、Python tensor布尔读取和 `torch.equal`，验证关联入口符合约定；未把该测试外推成整条原匹配算法无同步。

同一v2代码的strict/normal都测，另列原B0与冻结v1；四者同样本、同权重、同精度、同边界，各自新进程。没有只替压缩版本关闭检查。计时包括正常路径认证版本/边界断言开销，首次静态构造落在既有预热阶段，strict和normal遵循同一预热规则。

## 训练证据的范围已分开

1. `sglm/t02/loss.py:b0_loss` 原样冻结。v1训练结果只证明旧identity包装未破坏旧训练计算，不能证明压缩训练可用。
2. 新 `sglm/identity_supervision.py:identity_interface_loss` 是**仅identity的监督桥**。它在生成标签前拒绝非identity布局、非256/32×32坐标、非原格点锚点，才复用旧标签与CE辅助函数。粗标签与1025类在这里是明确限制，不是通用代表监督实现。
3. 细定位训练经 `model.localize()` -> `localization_adapter`；GT bootstrap仅在训练时建立代表ID关联，预测窗阶段调用新ID关联器。调用者替换定位适配器，梯度会进入该适配器。测试用一个仅用于测试的可学习平移参数验证这一点；生产定位头仍为原实现。
4. identity桥在bootstrap与预测窗两个阶段对旧loss/梯度做零容差测试。真实训练集还做固定4图、2步的配对检查：旧loss对冻结v1，新桥对v2，比较loss、所有参数梯度及更新后完整state_dict。此为一次性正确性检查，不报告精度提升、不继续训练、不用更新后权重验证。
5. **没有代表级压缩监督代码，也没有压缩器训练。** 多成员局部定位仍未实现。未来规则见独立设计文档 `REPRESENTATIVE_SUPERVISION_DESIGN_zh.md`，须先固定再进入训练。

## 验证和复现

沿用v1全部数据、坐标、权重、阈值、RANSAC与SR分母定义。val952保存扰动不变，test不读取；train仅使用冻结7912去重视图。权重哈希、plan/subsets哈希与冻结源码哈希在新配置固定。指标和求解只在预测完成后读GT，未将GT送入关联或定位。

在zzvr运行，输出目录必须不存在；下例是复跑目录，不覆盖本轮结果。

```bash
ssh zzvr
cd /mnt/sda/zhushihao/ZipMatch
export PY=/mnt/sda/zhushihao/Semantically-Guided-Lightweight-Matching/.venv/bin/python
export PYTHONPATH=.
export OMP_NUM_THREADS=4
export CUDA_VISIBLE_DEVICES=4

"$PY" -m pytest -q tests/test_representation_matching.py
"$PY" -m pytest -q
"$PY" scripts/representation_pipeline_v2.py check --output runs/v2_replay_check24
"$PY" scripts/representation_pipeline_v2.py evaluate --output runs/v2_replay_val952
"$PY" scripts/representation_pipeline_v2.py train-check --output runs/v2_replay_train2

# 每方法/每轮单独新进程，保留原CPU uint8 -> 仿射边界
export GPU=GPU-cb2b0088-8405-6617-efa1-a749f688608a
export CUDA_VISIBLE_DEVICES="$GPU"
"$PY" scripts/representation_pipeline_v2.py benchmark --gpu-uuid "$GPU" \
  --method normal --round 1 --output runs/v2_replay_normal_r1
# method可选legacy/frozen/strict/normal；三轮顺序由v2配置固定
```

仍使用原专用venv，无新增依赖或下载。CPU线程4、BF16、batch1，原24对，每对预热3/测5次/三轮，CUDA前后同步，监测GPU独占。输入为CPU uint8图和mask，包含归一化/传输/特征/表示/关联/定位/过滤/RANSAC，不含磁盘/模型加载/合成图像生成/GT指标。allocated峰值含模型/输入/静态索引/工作区，reserved另列。时延按实际报告，不用代表矩阵形状推导加速。

比较容差：模型点、分数、ID、几何矩阵、RMSE、成功标记、训练loss/梯度/更新后状态要求逐位或精确相等（atol=rtol=0）。通用坐标测试继续用FP64 atol1e-12/rtol0，整数输入转FP32 atol1e-6/rtol0。代表数量减少只用合成fixture验证接口，不报告实际压缩精度或加速。

新增文件：新匹配接口、新identity监督桥、测试、独立v2配置/运行脚本、两份文档；README仅增加v2入口。历史实现和结果不覆盖。本轮结束后仍停在模块一之前。

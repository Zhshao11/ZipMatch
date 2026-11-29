# ZipMatch identity 最小基座 v1

日期：2026-11-29。代码工作区：zzvr `/mnt/sda/zhushihao/ZipMatch`，分支 `codex/identity-foundation-v1`。从原仓库提交 `622aec2` 建立独立 git worktree，保留原仓库历史、数据、权重与实验目录。新增 remote 名 `zipmatch`，目标为 `https://github.com/Zhshao11/ZipMatch.git`；原 `origin` 不变。本轮结果见 `reports/identity_foundation_v1/`。

## 审查与复用结论

原仓库已经历 T02/T03/T05 及语义、选择、局部交互、轻量精匹配等后续实验。README 中的设计模板不等于已验证的 B0 结构；本轮选择原 T05 全量 B0，后续实验均不接入。不存在为本轮更换骨干或重训的必要。

| 环节 | 复用实现 | 本轮行为 |
| --- | --- | --- |
| 特征 | `sglm/model.py:Backbone` | 双模态输入适配、共享卷积与分模态 BN；FPN；32 维归一化粗描述子，16 维细特征 |
| 粗关联 | `sglm/t05.py:UniformB0(k=1024)` | 全部 32×32 查询，原相关/温度/no-match/0.01 概率阈值/互选 |
| 局部定位 | `sglm/t02/model.py:LocalCorrelation` | 源单点采样、SAR 7×7 细窗口、原共享线性投影与 softmax 期望；细 stride2，中心±6px |
| 训练监督 | `sglm/t02/loss.py:b0_loss` | 原双向粗 CE、no-match 权重0.25、坐标 SmoothL1 权重0.2；GT bootstrap 仅限训练 |
| 几何/指标 | `sglm/evaluation.py`、`sglm/geometry.py` | 原完整六自由度仿射与独立探针评价 |
| 无训练验证 | 冻结 T05 权重、952 保存矩阵、原24计时索引 | 新旧预测逐位比较、历史矩阵与指标完全比较 |
| 计时 | 最新 `benchmark_light_fine.py` / `benchmark_fhreg_t05_audit.py` 的统一外边界 | CPU uint8 至仿射完成；独占单卡、新进程、不带 hooks、不缓存特征 |

模型共37,219参数，无新增网络、语义头、聚合、选点、定位补偿或几何机制。历史实验代码留在继承的仓库中，当前配置、实例化路径和权重不加载这些模块。

## 数据、真值与现行协议

数据根：`/mnt/sda/zhushihao/data/vis_sar/OSDataset2.0`。使用 `Patch-level Subset/OSdataset/256/{train,val,test}`：原 train8044 对，按双模态联合解码内容键去重后7912对；val952对，test1696对。本轮不加载test、512或2.0新增区域。不创建新正式划分。原数据审计的跨split文件/解码重复列表为空，但原始卫星scene身份缺失，不能宣称地理场景完全独立。验证集已多次用于历史开发，不视作未见最终测试。

原配对patch没有逐对人工变换或点GT，假设原始光学与SAR已配准，对SAR施加保存的合成仿射。名义GT方向为光学/原SAR坐标至扰动SAR坐标。它没有消除原配对残余误差，指标只能解释为现有合成协议成绩。另有1对scene、72个控制点，起点/像素中心约定尚未从原标注核实；本轮不用该scene。

加载沿用 `_read_patch`、`AffinePairs256`：灰度光学复制三通道，SAR一通道，uint8/255，不做log或新增强；使用OpenCV原warp与有效mask阈值>.999。训练在线扰动为旋转[-10,10]°、尺度[.9,1.1]、每轴平移[-16,16]px、每轴shear[-5,5]°；顺序为 `T_translation @ T_center @ R @ H @ S @ T_minus_center`。val使用冻结逐对矩阵，不重新采样。训练plan与val plan、subsets、权重SHA由独立配置固定，并在每次入口启动时核验。

冻结权重由本项目 T03 从头训练产生，epoch18/step35604，未使用外部教师或外部匹配权重。源文件 `runs/t05_frozen_v1/checkpoint.pt`，SHA256 `f9ff3f377394514fce2dd72ef349d7a0a71a10d0b2d73a3bd59ce131e23efe90`。严格加载原state_dict，无改名或丢键。本轮不发布权重，不推定原始数据/项目之外的使用许可；SegFormer等历史教师的许可问题与当前运行无关。

## 架构与接口

```text
optical(3×256×256), SAR(1×256×256), valid masks
 -> unchanged Backbone/FPN, coarse descriptors + fine features
 -> IdentityBuilder (cache aliases + anchors + masks + batch-local CSR)
 -> unchanged full coarse association -> RepresentativeAssociations
 -> localize_identity -> unchanged LocalCorrelation -> LocalizedMatches
 -> existing score/finite/degeneracy filters + affine RANSAC
 -> matches, representative/association IDs, transform, offline diagnostics
```

`sglm/identity.py` 定义：

| 类型 | 字段与约定 |
| --- | --- |
| `Coordinates` | `original_hw/image_hw/feature_hw/crop_xy/crop_hw/resized_hw/padding_ltrb/valid_pixel_mask`；尺寸(H,W)，点(x,y)，padding(L,T,R,B)，零起点像素中心，align_corners=False |
| `OriginalFeatureReference` | 原描述子 `B×N×D` 与细特征 `B×C×Hf×Wf` 的引用；分别保留粗/细坐标元数据；不clone/detach |
| `Representation` | `representative_features B×N×D`、`representative_anchors B×N×2`、`representative_valid_mask B×N`、`support_indices B×M`、`support_offsets B×(N+1)`、`original_feature_reference` |
| `RepresentativeAssociations` | `batch_index`、两侧代表ID、分数、有效mask、关联ID；ID均在该batch项内解释 |
| `LocalizedMatches` | 源/目标精确点、分数、有效mask、原关联ID及关联记录；无效条目在统一出口按mask剔除 |
| `RepresentationBuilder` | 可替换构造器Protocol；当前仅 `IdentityBuilder`，其他模式直接报错 |

identity 保留全部row-major槽位，每个有效位置恰好一个代表；无效位置保留masked槽位，不作为候选。描述子是同一tensor对象；每行支持域只有原位置ID。CSR索引为batch内局部索引，不能把 `batch*N+id` 写入其中；offsets仅索引同一batch项的成员数组。不创建代表×原位置矩阵。

代表锚点是粗格中心 `(8*x+3.5,8*y+3.5)`，单位为输入图像像素。成员是该粗格的索引。最终源点沿用源锚点，目标点是旧定位头读出的亚像素坐标；接口不要求两侧都发生位移。定位搜索窗口是SAR细层7×7、stride2的局部采样，不能算作该代表的49个支持成员。当前定位器检查CSR，只接受identity单成员映射，多成员会抛 `NotImplementedError`，不会隐式取中心。

图像/特征转换：`image_xy=(feature_xy+.5)*(image_wh/feature_wh)-.5`，反向为逆运算。裁剪/缩放/padding：`image_xy=(original_xy-crop_xy+.5)*resize_scale-.5+pad_lt`。有效区域通过显式boolean mask保留，转换不clamp无效点。当前网络拒绝非256输入；通用元数据的非方形、非整数缩放、非对称padding测试不等于网络支持新尺寸。

对于正常SAR输入，`original`指调用者交付的SAR图像，即评测时已经扰动的图像；合成扰动矩阵是评测监督，不作为推理预处理元数据传给模型。推理接口无GT参数，只有图像、mask和权重。训练loss可读GT；离线评测在预测和RANSAC结束后才读取GT。

## 过滤、几何与指标定义

固定 coarse probability>=0.01、no-match拒配、原双向互选、原粗mask和局部窗口有效性；不加候选、不改分数、不增加精化。随后原求解器过滤非有限坐标/分数、score>=0，检查至少3点和源点非共线；OpenCV `estimateAffine2D`，RANSAC阈值3px、5000次、confidence .999、至少6内点，逐对 `cv2.setRNGSeed(20261125 % (2**31-1))`。没有新增不确定性或几何验证。

评价使用独立于32×32匹配格的16×16格中心探针，将名义GT投影至扰动SAR，只保留边界和双侧mask有效探针。每对几何误差为探针二维距离的RMSE。**SR@t = 拟合与评价有效且RMSE严格小于t的对数 / 全部样本对数**。求解失败、无有效评价点均保留分母，success=false。变换求解成功不等于SR成功。误差中位/P90按所有可评价的求解样本统计，包括RMSE>=5px；不只统计SR成功子集。

空间诊断保存全部对应数、源/目标及内点凸包面积占比、4×4格占用、PCA次/主奇异值比和近共线标记。诊断仅描述输出，不参与筛选。当前继承的coverage按点范围255归一化，凸包占比为归一化坐标面积；PCA比<.01只作诊断。

## 环境与可复用命令

在zzvr执行；所有输出目录必须不存在，重复运行换一个名字。共享环境不安装新包。已有Python3.10、Torch2.11.0+cu128、OpenCV/NumPy/Pillow/pytest满足需求；精确版本见结果provenance。历史可选教师测试因无transformers跳过，不影响当前基座。

```bash
ssh zzvr
cd /mnt/sda/zhushihao/ZipMatch
export PYTHONPATH=.
export PY=/mnt/sda/zhushihao/Semantically-Guided-Lightweight-Matching/.venv/bin/python
export DATA=/mnt/sda/zhushihao/data/vis_sar/OSDataset2.0
export CUDA_VISIBLE_DEVICES=4

# 当前接口测试；全仓检查改为 -m pytest -q
OMP_NUM_THREADS=4 "$PY" -m pytest -q tests/test_identity.py

# 不训练，冻结24对、两次运行与原B0/历史输出比较
"$PY" scripts/identity_foundation.py check --output runs/identity_replay_check24

# 正式旧协议952验证；使用源权重，不使用smoke权重
"$PY" scripts/identity_foundation.py evaluate --output runs/identity_replay_val952

# 原始配对图示例，无GT输入；真实扰动SAR输入应同时提供相应有效mask
"$PY" scripts/identity_foundation.py predict \
  --optical "$DATA/Patch-level Subset/OSdataset/256/val/opt3.png" \
  --sar "$DATA/Patch-level Subset/OSdataset/256/val/sar3.png" \
  --output runs/identity_replay_predict

# 一次性train-only小样本训练/梯度检查；固定4张训练图，2步
"$PY" scripts/identity_foundation.py train-check --steps 2 \
  --output runs/identity_replay_train2
```

训练检查沿用原AdamW lr=.001、weight decay=.0001、梯度裁剪5、BF16、batch4、原loss；从冻结模型加载，优化器独立新建，保存smoke.pt和完整梯度/样本流，绝不覆盖源权重。该入口限1..32步，不是正式训练或收敛证明。本轮有兼容权重，不需要过拟合或完整重训。若以后授权正式训练，先另报配置/预算，沿用T03的训练/验证隔离方式。

正式计时复用既有协议：24个冻结pair、每对预热3次、每轮测5次、三轮，batch1 BF16，Torch线程4，CUDA前后同步，新进程单模型、不缓存特征、不带hooks；外边界CPU uint8图像+mask至仿射完成，包含copy/归一化/H2D/所有模型阶段/坐标D2H/过滤/RANSAC，排除模型加载、磁盘读取、合成图像生成与GT评价。分配显存含常驻模型/输入/临时工作区，预热后reset_peak再记录，allocated与reserved分开，不扣workspace。

```bash
# 先查询物理卡并确认没有其他CUDA计算任务，不中断他人进程
nvidia-smi --query-gpu=index,uuid,name --format=csv,noheader
export GPU=GPU-cb2b0088-8405-6617-efa1-a749f688608a
export CUDA_VISIBLE_DEVICES="$GPU"
"$PY" scripts/identity_foundation.py benchmark --gpu-uuid "$GPU" \
  --method identity --round 1 --output runs/identity_replay_timing_identity_r1
# legacy同命令仅换--method；三轮顺序legacy/identity、identity/legacy、legacy/identity
```

脚本在开始和每对前后检查GPU独占、UUID一致；任何占用或查询失败都停止。CPU与整机其他GPU可能共享资源，不将本次结果推广为所有设备的速度。identity包装的CSR合法性检查与追溯开销被计入，绝不以理论量替代实测加速。

## 验收与边界

`tests/test_identity.py`覆盖别名/一一对应、batch局部CSR非法索引、图像特征坐标往返、裁剪/缩放/非方形/padding、空候选/无效mask/拒配、多成员报错、关联追溯、固定seed重放、训练loss/全部参数梯度、几何失败分母、严格阈值，以及原B0前向/反向一致。浮点坐标独立预期值与往返使用FP64 atol1e-12px、rtol0；整数输入会先转FP32，避免非整数缩放比例被截断，相应独立数值检查atol1e-6、rtol0；模型预测、loss、梯度、几何矩阵与历史指标要求逐位/精确相等，atol=rtol=0。不同硬件/精度若不能逐位复现须另行解释，不能自动放宽本轮容差。

本轮停止于identity基座，不实现模块一语义自适应聚合、模块二压缩定位补偿、模块三不确定性/新几何验证；不下载教师、不生产伪标签、不扫参数。未来多成员定位、语义压缩及未参与选择的最终test均未开展，需下一轮明确任务。

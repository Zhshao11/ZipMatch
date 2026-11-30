# 无语义压缩—支持域恢复基座

本轮只做冻结推理。主比较 A1/B；C 是跳过恢复及精化的不完整诊断，不能作为正式精度基线。未接入语义、训练或新网络。运行结果及实际运行提交见 `reports/minimal_compress_recover_v1/`，不覆盖历史结果。

## 路径和接口

`FrozenRecoveryMatcher.forward(optical, sar, optical_mask, sar_mask, *, image_bindings, profile=False, trace=False)` 接收 batch1 原生256图像：光学1×3×256×256、SAR1×1×256×256、bool有效区域；每侧显式 ImageBinding 包含样本ID、模态、预处理身份及实际归一化输入SHA256。推理签名不接收GT。仅支持该尺寸；不同/非整除网格由表示和恢复模块单独测试，不能据此宣称骨干支持任意分辨率。

A0 原样调用 B0Full.predict。A1/B 使用相同冻结描述子、关联、候选预算、成员恢复和 LocalCorrelation。A1使用identity单成员支持域，B使用固定不重叠2×2桶。C与B的代表及被预算接纳的候选完全相同，只输出锚点、不恢复、不精化。

32×32原始网格得到16×16=256槽位，每桶≤4有效成员；空桶保留但屏蔽。代表为按固定成员顺序求和的有效原描述子均值再归一化；近零均值按最小非零成员ID回退，成员全零则代表零，分别计数。identity直接引用原描述子，不重新归一化。代表锚点为有效成员坐标均值。保留原始描述子及细特征引用，没有稠密代表×原位置矩阵。

`PackedRepresentation` 包含v2 Representation、B×R×4成员缓存、有效mask、B×R长度及B×N原始有效mask。CSR的B×(R+1) offsets指向每个样本自己的B×M indices；成员ID仅在样本内部有意义，尾部padding=-1，M为batch内最大有效成员总数。边缘桶允许不足4成员，固定R=ceil(H/2)ceil(W/2)。identity保留旧CSR约定（无效位置仍占单成员行），有效恢复缓存屏蔽这些行。

关联实际读取 representative_features，B相关矩阵为256×256而非1024×1024；复用原概率、互选、no-match及0.01候选阈值，直接输出整数代表ID。k_rep=1表示每个源代表至多一个目标支持域，不限制单个域只能恢复一个成员对。

E=1024、C=16384、P=1024、F=1024，A1/B共用。支持域按代表概率降序、源/目标/关联ID稳定排序，C预算按完整支持域乘积接纳或拒绝。读取原始成员描述子，按实际支持域大小分批bmm（≤4×4），不计算padding乘积、不全图重搜。局部互NN并列取最小原始成员ID；零范数、非有限、负相似度拒配。成员原始点积排序，与代表概率不相乘。去重及源/目标冲突按排序保留首个，再应用P/F，最后按源成员ID排序。F是进入一次批量精化的点对上限；非空为一次批量调用，非逐点1024次调用。

成员ID经原始网格宽度及Coordinates转为图像坐标，随后调用双方共用冻结 LocalCorrelation；锚点不参与B最终坐标。细特征步长必须2；源查询半径0、SAR7×7窗口（±6px），原投影层、温度、softmax偏移及mask原样复用。支持域成员与定位窗口不同。输出原图点、成员ID、代表ID、关联ID、代表概率、成员相似度、有效性、拒配/预算统计。C和A0不存在成员相似度，用null而非伪造分数。A1/B几何过滤分数为成员相似度，A0保留原概率；回归要求最终坐标、原概率及几何逐项零容差相同，不宣称两个score字段数值相同。

## 固定评测与资源口径

配置保存checkpoint、952对val清单、24对测速子集的SHA256及旧保护文件SHA256；参数均冻结。光学—SAR合成仿射验证沿用既有清单，不创建测试集。GT只在预测和几何求解完成之后用于指标；合成数据的输入生成/磁盘读取不计时。SR@t=所有样本中求解有效且固定可见probe点RMSE严格小于t像素的比例，t=3/5；失败保留分母。RMSE中位数/P90仅含成功求解样本（包括超过SR阈值者）。完整仿射RANSAC阈值3px、最大5000迭代、置信度0.999、至少6内点、seed20261125，零分数阈值，沿用原退化检查。

离线支持覆盖：有效光学原网格中心经名义仿射投影到有效SAR网格格子，统计所对应支持域及成员对是否被保留。各路径同一分母；这是名义仿射网格诊断，不是物理稠密对应召回。最终/精化前匹配误差统计所有输出预测，不只正确点或RANSAC内点；不与probe RMSE混淆。

主计时从CPU uint8图像及mask开始，包含归一化、H2D、实际输入哈希验证、特征、CSR/索引及搬运、关联/筛选、恢复、精化、D2H、过滤和仿射求解。排除模型加载、磁盘和合成warp/GT。RTX5090，BF16 autocast（相关恢复显式float后仍遵循autocast）、batch1，Torch线程4；每对预热3次、测5次、固定24对、一轮。normal/strict所有路径分别用新进程、单模型、独占同一GPU测量；全调用前后CUDA同步，预热后逐次重置峰值，报告allocated与reserved（不混用）。不缓存图像特征。阶段profile单独同步测量，输出与主调用零容差比对；阶段中位数不能相加当总延迟。A0阶段拆解仅为profile，主计时始终旧predict。

normal保留必要内容/边界检查，strict额外枚举CSR覆盖；CPU排序、哈希及同步可能抵消相关矩阵减少的收益，全部计入。A0无新增CSR，不人为加检查使之变慢；A1/B使用相同模式。

## 可运行命令（zzvr）

```bash
cd /mnt/sda/zhushihao/ZipMatch
export PYTHONPATH=.
export OMP_NUM_THREADS=4
export CUDA_VISIBLE_DEVICES=GPU-cb2b0088-8405-6617-efa1-a749f688608a
PY=/mnt/sda/zhushihao/Semantically-Guided-Lightweight-Matching/.venv/bin/python
$PY -m pytest -q
$PY scripts/minimal_compress_recover.py check24 --output /tmp/zipmatch-check24-new
$PY scripts/minimal_compress_recover.py check24 --check-mode strict --output /tmp/zipmatch-check24-strict-new
$PY scripts/minimal_compress_recover.py evaluate --output /tmp/zipmatch-eval952-new
# 每个path/mode各运行一个独立进程（A0 A1 B C × normal strict）
$PY scripts/minimal_compress_recover.py benchmark --path B --check-mode normal --gpu-uuid "$CUDA_VISIBLE_DEVICES" --output /tmp/zipmatch-benchmark-B-new
$PY scripts/minimal_compress_recover.py predict --path B --optical /path/optical.png --sar /path/sar.png --sample-id my_pair --output /tmp/zipmatch-predict-new
```

输出目录必须不存在。predict只接收原生256图片，可显式传 `--optical-mask`/`--sar-mask`，否则全图有效；不读取配准真值。无训练命令，新入口train(True)/matching_loss显式拒绝，旧训练桥及localize()保护未变。现有环境Torch2.11+cu128、OpenCV5，沿用仓库依赖和既有T05冻结checkpoint，不下载权重。权重来源、限制继承已有权重/数据审计；本轮不重新授权分发权重，交付只保存标识。

## Review导航与边界

- `sglm/m1/minimal_pipeline.py`：冻结入口、身份、四路径、原图坐标输出。
- `sglm/m1/minimal_bucket.py`：2×2分桶、CSR和认证、缓存。
- `sglm/m1/recovery.py`：E/C/P/F预算、局部互NN、共同成员定位适配。
- `scripts/minimal_compress_recover.py`：无GT推理、离线诊断、全分母指标和独占测速。
- `tests/test_minimal_compress_recover.py`：覆盖/掩码/边缘/坐标/预算/因果性/完整相关禁用/旧保护回归。

局限：仅batch1原生256推理；一对一代表候选可能漏召回；冻结权重面对均值代表有分布失配；CPU筛选及身份检查尚非最优；一轮固定24对测速不能说明跨设备稳定加速。没有语义或可学习压缩，没有新补偿机制，推理验收不能证明压缩训练监督成立。完成后只等待code review，不自动扩展模块。

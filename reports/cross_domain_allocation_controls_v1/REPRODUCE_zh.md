# C/H 跨域名额控制：冻结契约与运行说明

本轮是无训练、显式开启的机制控制；生产 B 不导入新模块。952 对已反复用于诊断，不是独立泛化验证。

## 审计起点与复用

远端 `/mnt/sda/zhushihao/ZipMatch` 起点为干净的 `c7e847ff36e861f617c9459bcf790759a6f1cf92`，原分支 `codex/member-score-diagnosis-v1`，新增分支 `codex/cross-domain-allocation-controls-v1`。

上一轮实际运行代码 `5c087ee194398eac12906267edd22a44c4585751`，最终交付 `c7e847ff36e861f617c9459bcf790759a6f1cf92`。核对 Git 差异：二者只差 `reports/member_score_diagnosis_v1/` 结果、复核脚本和文字；`sglm/`、`scripts/`、`configs/`、`tests/`、`docs/` 没有计算逻辑差异。不能将报告提交误认为另一次推理代码版本。

复用 `prepare` 的边来源/域独立性/原 B 可行性检查、`frontier_for_domain` 的原评分精确枚举，以及原 `fixed_k_context('normal_B_capture')` 只捕获的成员矩阵。复用原 native Coordinates、`localize_member_pairs`、原 score 过滤和原仿射估计。原文件不改。训练路径和保护不动。

## 共同局部表及并列

每个域是已接纳的双侧支持域对；2×2 特征位置分区下每侧最多 4 成员，局部评分矩阵最大 4×4。每条 E 边须唯一，源/目标不能被多个域共享；否则显式拒绝，不把连通分量冒充支持域对。

每个可行 k 精确枚举原评分最优匹配；主目标并列取最小规范成员边 ID 集，与上一轮局部表相同。所有 D0/G0/C/H 固定 k 都只能用这一份 M_d(k)。

全局名额主目标并列固定为：域按原代表 ID 对升序，取字典序更大的 k 向量。H 也以这个向量逐块字典序定解。此处是稳定的原 ID 规则，不看 GT。它与历史 G 的“全局边集字典序”可能不同，必须逐对比较，不能冒称同一个结果。D0 逐域 k 不变，因此应与历史 D 完全相同；仍由代码验证。新 G0 重新执行共同后端。

## C：精确中心化

原 IEEE score 无损编码为整数 / 2^e。各域均值取全部有效候选 E_d（包括原矩阵中的负分，沿用冻结 E），不只取互选或正边。以各域边数 LCM 作额外整数缩放，精确计算 `V*LCM - k*sum*LCM/edge_count` 并做固定 K DP。没有 FP32/BF16 重新中心化、标准差、温度、epsilon 或可调系数。输出仍为原始记录与原 score。

空图/总 K=0 合法；没有候选的域没有可选非零 k。逐域 front 包括唯一空匹配 k=0。固定 k 减去常数，所以完整原最优集合不变，含近并列、不同候选数的暴力测试。

## H：双侧实际成员覆盖 MIP

网格原定义保持 4×4：每个实际粗成员 `(x,y)` 映射为 `clip(int(x/255*4),0,3)`；计占用集合，不重复计点。使用 `member_coordinates` 从原 Coordinates 获得输入坐标，不能用锚点、支持域中心、GT 或细定位输出。

D0 的源、目标占用格数分别为下界，H 只要求双侧格数不少于下界，不要求同具体格、不要求每域非空。每域 one-hot z_dk，固定总 K；二侧各16个二元 y 与 z 的覆盖通过 `y<=sum covering z` 及 `y>=each covering z` 精确关联，杜绝虚假覆盖。目标仍是原评分整数总和。D0 是实际传入求解器的已知可行初解。

若 G0 已满足双侧覆盖，精确 DP 上界被可行解达到，可直接证明最优。否则复用已安装 SciPy 1.15.3 附带 HiGHS 1.8.0 的底层接口，不安装依赖。H 每样本在独立 CPU 子进程运行，规避已观察到的长寿命进程原生内存崩溃（根因尚未定位，不能断言是哪一库单独造成）；启动/IPC纳入60秒预算及成本。子进程只接收局部表和推理粗坐标覆盖，不接收图像、GT或后端输出。异常/超时显式保留D0并记录；完整运行不拼接崩溃前记录。该接口属于 SciPy 内部 API，本配置固定版本；其他版本须重新验收，不能悄悄替换。

冻结：60 秒/对，总墙钟预算含模型构建及并列阶段；1线程、seed20261125、parallel off、MIP relative/absolute gap=0、feasibility tolerance=1e-7。精确整数 cost 先除公因子，所有可行目标绝对和要求 `<2^50`，否则拒绝。每个返回解用 Python 整数精确核对 K、一对一、原边、M_d(k)、OR占用、双侧下界和 `G0>=H>=D0`。

HiGHS optimal 是浮点接口求解器给出的最优证书，不是我们另行完成的有理数分支定界证明。区分 exact feasible verification、solver optimal certificate、exact DP upper-bound certificate。记录求解器原始 dual bound/gap、保守整数上界、incumbent、状态、时间和异常。超时显式保留已核验 incumbent；异常保留可行初解/已核验 incumbent，绝不标 optimal。若输出仍为 D0，单列；若没有改善原目标，也单列，不从主表剔除。

主目标固定后，用等式锁住原整数目标；按每12域一块，以 base5 编码 k 向量依次最大化，固定每块最优值。无 epsilon，块整数小于 5^12。若并列阶段超时，主目标证书和并列规范是否完成分别记录，不能冒称完全定解。

## 运行顺序与成本

先单元测试、固定24对工程门禁，再正式952。24只核对工程成本，不据 SR 调参。参数固定后运行代码先提交，再启动正式结果。

评价运行共同捕获一次现场 B（包括实际 K），对 D0/G0/C/H 全部重新跑原细定位及几何；逐对 E 和每条 score 对历史精确相等。诊断开/关 B 在24对逐值相同，完整952 B 对旧记录逐值相同。选边和最终几何完成后才做本轮 GT 审计。所有共有边的真实细定位输出逐值比较。

单独 `cost24` 逐方法完整运行：CPU uint8及mask -> 预处理/输入hash/H2D -> 现场 B/矩阵捕获/K（包含B后端的真实成本） -> 实际成员坐标/D2H -> 局部表与均值/覆盖表 -> 相应方法的分配 -> 原细定位、过滤、D2H、最终几何。H包含D0参照与G0上界；C不计算H。单独报告局部枚举、均值/覆盖表、DP/MIP、后端、完整耗时。GT、磁盘、模型加载、合成warp、缓存回归和序列化不计时。CUDA块前后同步，3个固定B预热、batch1、BF16、同GPU、一次24对观测。它是带Python审计的机制控制成本，不作生产提速结论；也不把历史缓存重放称部署时延。

## zzvr 命令

```bash
cd /mnt/sda/zhushihao/ZipMatch
export PYTHONPATH=.
export OMP_NUM_THREADS=4
export CUDA_VISIBLE_DEVICES=GPU-cb2b0088-8405-6617-efa1-a749f688608a
PY=/mnt/sda/zhushihao/Semantically-Guided-Lightweight-Matching/.venv/bin/python
$PY -m pytest -q
$PY scripts/cross_domain_allocation_controls.py check24 --output /tmp/allocation-controls-check24-new
$PY scripts/cross_domain_allocation_controls.py full952 --output /tmp/allocation-controls-952-new
$PY scripts/cross_domain_allocation_controls.py cost24 --output /tmp/allocation-controls-cost24-new
```

输出目录必须不存在，不覆盖历史。配置在 `configs/cross_domain_allocation_controls_v1.json`，权重/清单路径、hash及原RANSAC配置继续来自冻结基座与run provenance。所有求解失败/超时仍留在952主表及成功率分母内。统计使用238父图配对cluster bootstrap2000次；父图以上scene相关性未知仍明确保留限制。没有训练、组合C+H、参数搜索或默认生产算法修改。

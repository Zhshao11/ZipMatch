# 成员评分机制诊断：域内、跨域与并列

实际起点6a89169f6b2710a15bca858a7e50f030bade1767，工作区干净；新分支codex/member-score-diagnosis-v1。只增加诊断代码、配置、测试与说明，不改生产B或旧精确G求解器。B/G旧结果先核验完整运行提交、配置、checkpoint/清单/源码hash、全部E边/原score；每个样本记录输入缓存SHA。D和keep对照只通过原冻结LocalCorrelation、最终原过滤/仿射RANSAC；无新评分、几何筛选、候选/预算扩张、精度切换、训练、语义或阈值搜索。

## GT-free选择

D按原B的每个支持域输出k_ab精确求解，G按总K精确求解；D_keep/G_keep仅在各自主目标精确最优集合内最大化与B的交集。主目标使用既有IEEE float.as_integer_ratio无损共同2幂整数编码，第二目标为重合整数，第三目标才是原稳定成员ID次序；没有epsilon、量化、新评分或GT。

域来源以原representative_source/target及association检查，要求每边唯一；实际端点不能跨域共享。若共享，明确抛错并写pair/stage/error，不错误独立求解、去重或把连通分量当域。本固定952既有S2为双侧互选代表对，理论独立仍以逐样本实际检查为准。B域数量可行证据、双侧一对一、边/score包含、D每域恰好k_ab、所有总K、G>=D>=B和keep同主目标均用显式require异常（非仅assert）。Python -O专门测试这些关键审计不会消失。

每域最多4×4，枚举所有部分匹配记录每个基数最佳原始目标及其精确解数量；k=0也记录唯一空解。域内主目标最佳canonical边集和最大B重合边集分别保留；全局DP同时追踪主目标、canonical并列解、keep并列解以及主最优解数量capped2（1唯一，2至少两个）。不导出全局指数规模最优解集合，局部解数为确切整数。

B/G优先复用冻结日志；为取得共同细特征缓存现场重跑一次B并逐张量/矩阵/内点核对历史。24对另对捕获上下文开/关回归。相同成员集合和原score/来源在同一当前输入下可复用共同后端结果；记录backend_source，不将不同集合的结果拼接。所有选择/拟合完成后才首次读取GT作本轮诊断。

## 分数并列与替换

- 重复分数excess=(边数−唯一score数)/边数；另报落在重复score组的边比例，不等同于目标多解。
- 行/列最大值并列按精确原BF16值计；域内每基数最优解唯一性、B是否其固定k的主最优、D主目标严格提升/不变域数，以及G主最优是否多解分开报告。
- 竞争排名strict=1+严格高分边数；stable额外按更小目标/源ID打破同分，用于复现原argmax互选。row/column竞争最高分与本边score差、同分组数保留。
- B→D、B→G、D→G分别记录共有/新增/删除集合，再按pair和域统计，不任意配对新增/删除边。keep相对D/G集合变化另列。
- 全候选边只保存**粗连续残差诊断**，不把它写成精定位后GT5；只有该方法实际选择并经过原后端的边有实际精化结果。未选边post_by_method=null，不能读成错误或正确。

GT残差方向为光学源x经dataset float32 A_forward到augSAR，与实际目标y的欧氏距离（px）；源粗中心(8x+3.5,8y+3.5)，本轮原生256无crop/resize/padding。原名义G只用于离线统计，不能进选解。

保留既有“全部预测残差<5”的GT5计数以可比；同时逐边标注GT_outside_FOV/target_coarse_region_invalid/nonfinite，只有GT_evaluable且有有效后端输出时才填GT5_evaluable，其他null。另报告可评价正确数、不可评价原因与总分母，不自动当正确、不静默删样本。名义G命中和真实物理对应准确率、SR不是同一概念。

## 跨域与覆盖

每域保存B/D/G/keep数量、候选原分数均值/极值、所有基数V_ab(k)精确分子、边际V(k)-V(k-1)、正确数/残差/位置。只有验证域端点独立后才称边际是全局DP分配基础。数量增/减与分数偏高的关联单独报告，不仅据相关断言校准失效。

沿用4×4空间网格，源/目标各记录全部输出及实际GT5正确点的占用直方图、占用格数、HHI、最大格比例、归一化熵；正确点凸包/GT3覆盖亦保存。无点的熵/HHI为null、格数0；support域有输出数、有GT5正确点域数与图像覆盖分开，不能互代。逐pair macro与按边micro都报告，保留父图ID，238个核验512分发父图cluster配对bootstrap2000次；上级scene来源仍未知，不称独立新测试集。

## 复现（zzvr）

```bash
cd /mnt/sda/zhushihao/ZipMatch
export PYTHONPATH=.
export OMP_NUM_THREADS=4
export CUDA_VISIBLE_DEVICES=GPU-cb2b0088-8405-6617-efa1-a749f688608a
PY=/mnt/sda/zhushihao/Semantically-Guided-Lightweight-Matching/.venv/bin/python
$PY -m pytest -q
$PY scripts/diagnose_member_scores.py check24 --output /tmp/member-score-check24-new
$PY scripts/diagnose_member_scores.py full952 --output /tmp/member-score-952-new
```

输出目录须不存在，既有Torch2.11/cu128 BF16/batch1、OpenCV5、T05权重与952清单，不下载模型。本轮只记录diagnostic walltime，不与历史normal延迟比较。关键异常写blocking_failure，停止报告不完整的全量结论。

Review：member_score_diagnosis.py为纯无GT精确目标及keep逻辑；member_score_audit.py为独立GT/rank/集合/coverage记录；diagnose_member_scores.py为先完整推理后GT、旧缓存哈希回归和共同后端入口；tests/test_member_score_diagnosis.py为域内/跨域/并列/keep/空负分/共享成员阻塞/GT隔离/集合重构/-O审计。

## 从保存日志独立复核

```bash
PYTHONPATH=. $PY reports/member_score_diagnosis_v1/summarize.py --input /tmp/member-score-952-new --raw-history reports/b_loss_diagnosis_v1 --fixed-history reports/member_selection_fixed_k_v1 --output /tmp/member-score-delivery-new/summary
```

统计器不加载网络/图像/原特征缓存：原E与score从受hash保护的历史读取，精确重算D/G/keep、多解和固定k、rank、集合差及全部最终RANSAC。输出候选边及替换边csv.gz、逐对与逐域表。若需要重建图与报告，将full952与summary放到plot.py/write_report.py同级，先运行plot.py，再运行write_report.py。所有输出目录须不存在。package.py只用于本地implementation镜像旁的交付校验，服务器复现实验无需运行。

实际运行代码提交5c087ee194398eac12906267edd22a44c4585751；B/G缓存实际推理提交1ea445604c5467bc72c5a7d90b7327942c936008，前者只新增诊断，后者功能未改。347 passed、1 skipped，新测试14项。复核和结果交付提交不冒称之前缓存的运行版本。

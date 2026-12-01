# 固定S2、逐对固定K的精确部分匹配 v1

## 执行前审计与冻结边界

实际起点496e3eda9f257e9c1d2c0574232355fc842438c8（后于参考05272f8及其他成员实验），工作区干净；新分支codex/member-selection-fixed-k-v1。保留历史，原生产默认路径和保护文件不改，只新增加显式实验/选择器、配置、测试、说明。

原实现S2由minimal_pipeline的select_support_pairs产生；recover_members读取原始描述子q/k，按支持域精确大小分批torch.bmm(q.float(),k.float().T)，当前BF16 autocast使bmm输出为BF16。评分是这个**实际bmm输出值**，不再归一化、不乘代表概率、不加温度或dual-softmax。局部argmax互NN→finite/非负/非零范数检查→按成员score及ID稳定排序→重复/冲突→P/F→canonical源ID/目标ID排序→LocalCorrelation→valid过滤→原完整仿射估计。

E_n取原S2内所有有效成员的可计算边：像素/粗网格mask有效、非零原描述子、分数有限；不以互NN或非负分决定E。原952原始比较总数1257948，其中50条负分边原B不选，本轮仍保留，求解器支持且不得因负分少于K。原B的B_n在精定位入口（不是输出/内点）取K_n。旧mask/CSR/坐标不改，原50条是负分而非无效mask。任何意外非有限、重复、非法/缺失边、B非一对一或同边分数差异均报pair ID阻塞，不调整K或补边。

预审计952记录：B_n均属于E_n且分数逐值相同、双侧一对一，作为可行证据；S2源/目标成员跨域共享数均0，每域≤4×4。后续正式audit命令计算真实连通分量及匹配容量，再逐样本审计。下游LocalCorrelation固定源、只偏移目标；valid可能删除；几何finite/score≥0可能再过滤，记录删除数不补点。新解不会再经旧互NN筛选。

## 一个主算法及精确性

solve_fixed_k(edges,K)不接收GT/坐标/候选真值/阈值。输入每条边含source/target、原score和原domain/association来源；拒绝重复、非有限、非法K/ID。输出恰好K条原记录、原score、精确目标值、可行状态、真实分量及各基数前沿、耗时。

1. 从带模态的源/目标节点构建**真实二分图连通分量**，不假定域就是分量。共享成员会合并分量；超过已验收4×4能力时显式拒绝，不错误独立求解。
2. 每个分量枚举全部部分一对一匹配，得到k=0…capacity每个基数的最大权值和原边集合。
3. 全局DP：D[t,k]=max_j(D[t-1,k-j]+W_t[j])，总基数恰好K；不固定每域基线数量，不各域选满。不可行报InfeasibleMatching，K=0直接合法空集（capacity未计算记null）。
4. 归纳证明：真实连通分量没有共享成员，全图可行解可唯一分解为各分量部分匹配；每个局部枚举精确，DP穷尽总K的所有基数分配，因此得到原目标的全局最优。

评分用float.as_integer_ratio()无损表示为n/2^p，统一最大p左移分子后做Python任意精度整数加法/比较。这是**精确二进制有理数编码，不是有损整数费用量化**；没有小数round，没有扰动原score。下游仍原bmm数值/dtype，整数只用于内部比较和审计。baseline_numerator是可行下界，固定K目标不得更低，容差0；展示float objective仅作阅读。

并列：先canonical源/目标/来源排序，最优集合按canonical边ID词典序最小。DP用精确位集表达这一规则，无无序容器依赖。输出仍B原canonical源ID再目标ID顺序，不单独调整RANSAC顺序。内部整数、位集绝不传入下游score。

## 接入与成本边界

fixed_k_context(mode='fixed_k')只在独立研究进程临时包装minimal_pipeline.recover_members；旧默认完全不变。正常B恢复执行一次并得K，同时保留它已计算的原bmm矩阵；将同S2原边/评分搬至CPU，求精确K，然后以原来源/score构建RecoveredMemberPairs，进入共同localize_member_pairs。不再互选、不再补筛、不新算描述子相关。

normal_B_capture用于诊断原E/B，不用于正常B主测速；normal_B主测速直接原B.predict链路。新方法部署等价计时**现场运行原B成员恢复获得K**，并包含矩阵保留、D2H、索引/审计、CPU求解、H2D、原精定位、D2H及原几何。缓存audit只用于可行性与目标复核，不能称部署推理耗时。

完整计时：固定24对、batch1、Torch线程4、RTX5090 GPU4、BF16 autocast，每对预热3测5，前后CUDA同步，normal/fixed各新进程单模型、独占GPU检查；CPU uint8图像+mask到原几何输出，排除磁盘、模型加载、合成warp/GT。与上轮正式协议一致，一轮。profile单独测原B成员恢复生成K、原矩阵D2H/索引/审计、纯选择器、选边H2D；不能相加阶段中位数当总时延。

allocated/reserved显存单列；Linux进程RSS/高水位RSS包含常驻模型/初始化，明确非纯选择器。选择器Python分配用单独tracemalloc调用（cached edges）测峰值，不混入正式延迟；缓存audit的生成来自已有历史特征/推理，正式新增缓存生成成本不可从读取旧文件伪造，另报当前现场原B恢复阶段和完整normal_B成本。没有超时上限，求解异常即写blocking_failure并停止；失败成本如发生保留walltime，不删除后续指标分母。

## 复现（zzvr）

```bash
cd /mnt/sda/zhushihao/ZipMatch
export PYTHONPATH=.
export OMP_NUM_THREADS=4
export CUDA_VISIBLE_DEVICES=GPU-cb2b0088-8405-6617-efa1-a749f688608a
PY=/mnt/sda/zhushihao/Semantically-Guided-Lightweight-Matching/.venv/bin/python
$PY -m pytest -q
$PY scripts/member_selection_fixed_k.py audit --output /tmp/fixedk-audit-new
$PY scripts/member_selection_fixed_k.py smoke1 --output /tmp/fixedk-smoke-new
$PY scripts/member_selection_fixed_k.py check24 --output /tmp/fixedk-check24-new
$PY scripts/member_selection_fixed_k.py full952 --output /tmp/fixedk-952-new
# 两个独立进程，不同时运行；输出目录必须不存在
$PY scripts/member_selection_fixed_k.py benchmark --path normal_B --gpu-uuid "$CUDA_VISIBLE_DEVICES" --reference /tmp/fixedk-check24-new --output /tmp/fixedk-time-B-new
$PY scripts/member_selection_fixed_k.py benchmark --path fixed_K --gpu-uuid "$CUDA_VISIBLE_DEVICES" --reference /tmp/fixedk-check24-new --output /tmp/fixedk-time-K-new
```

沿用原T05 checkpoint、validation_plan/subsets SHA与全部冻结源码SHA，记录实际运行完整提交。952清单是反复用于诊断的开发评价材料，不称独立新测试集。无训练、评分归一化、几何筛选、语义或超参搜索。真值在两条完整推理及几何之后只用于离线指标；选择器签名只有原边和K。

## 测试与Review

fixed_k_matching.py：输入/实际分量→局部穷举→全局DP→原score/来源输出；fixed_k_inference.py：同次原bmm保留/边审计/现场K/共同定位；member_selection_fixed_k.py：完整冻结审计、正式评测与独占测速。

测试覆盖小图各K全图暴力、稀疏/矩形、截断反例、负/全负/零、K=0/容量/不可行/非法、空/重复/非有限、并列重排、域间K重分配、跨域共享成员真实合并、精确float微差、可行基线下界、原模式零差异、原成员坐标/来源/score及状态冻结。无新求解库，使用Python整数精确求解，非贪心近似。


## 离线指标与报告复算

```bash
PYTHONPATH=. $PY reports/member_selection_fixed_k_v1/summarize.py --input /tmp/fixedk-952-new --history reports/b_loss_diagnosis_v1 --delivery reports/member_selection_fixed_k_v1 --output /tmp/fixedk-delivery-new/summary
```

统计器读取两个benchmark目录与缓存audit成本、全部原始边和结果；不加载网络，精确重算固定K目标和最终RANSAC。extend.py、plot.py、write_report.py以脚本所在结果目录为根，在full952、feasibility、两个benchmark和summary同级齐备后依次运行，可重建共享边审计、图和报告。数值复算不需要package.py；后者是本地implementation镜像旁的打包校验器。

运行提交1ea445604c5467bc72c5a7d90b7327942c936008。后续只加入一个改变/移除评价GT的测试（c88c0481d5fbfea16984b03c9a6457bfbb43f8bc），功能算法未改；原套件332 passed/1 skipped，新增后完整套件333 passed/1 skipped，日志均保留。

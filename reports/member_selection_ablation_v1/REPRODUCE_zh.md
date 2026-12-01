# 固定S2成员选择五组消融 v1

基座05272f889c9f682115981a9293f71f8597bb2c34，工作区干净；新分支codex/member-selection-ablation-v1。本轮只增加实验入口，不替换生产算法。固定952顺序、24门禁、原T05权重、BF16、图像预处理、2×2表示、原代表关联及E/C接纳支持域、细特征、LocalCorrelation、最终仿射RANSAC、seed20261125。所有旧保护文件SHA核验。

## 五组定义

1. mutual：原成员局部双向互NN、非负/非零范数过滤、冲突/P/F。逐样本S4、边、定位张量与最终估计对照既有日志零差异。
2. hungarian：在相同S2所有allowed边构成的二分图上全局最大化原始成员相似度之和，SciPy1.15.3 linear_sum_assignment。无效/负分/零范数边沿用原过滤；S2之外无边，禁止新增全图描述子相关。每个源增加拒配dummy，权重0；不存在的真边权重-1e12。按原整数ID排序，SciPy确定性并列处理，不加epsilon改变目标。无强制新增匹配数，零分真实边与dummy相同权重时遵循确定性求解；可输出比互NN更多点，仍P=F=1024。当前代表一对一、不跨桶，图由不相交候选域组成，所以全局最优也可分解成各小域的最优；不是全图开放跨域匹配。
3. mutual_geometry：原互NN选择后、共同精定位前，在真实粗成员坐标上调用原完整仿射RANSAC，保留返回内点；不改坐标，不回退、不补点。原3px阈值、5000迭代、confidence .999、min6内点、score≥0、原seed。预求解失败就返回空点集并计最终失败。随后原LocalCorrelation及原最终RANSAC。此协议由用户确认，不能把它等同于所有“几何一致性”方法。
4. hungarian_geometry：同上，但前段是匈牙利。
5. oracle：沿用上一轮审计的B_diag_member_selection缓存：同S2/同比较范围，按真值粗连续残差排序贪心一对一，非负/非零过滤仍保持；点数≤该样本mutual实际S4；真实成员网格坐标进入原定位头，禁止注入连续真值目标。单独gt_assisted，非可部署/严格上界。已有Oracle结果完整复用，不将新提交冒称其实际运行版本。

另报hungarian_same_count辅助对照：匈牙利全局目标求解后按原score/ID截到该样本mutual实际点数。它不是带基数约束的匈牙利最优解，仅用于区分输出数量效应，不与主五组混同。

主五组共享原全局P/F预算1024，**不要求所有方法输出点数相同**；每组实际点数、精度/纯度/空间覆盖均报告。Oracle实际预算更紧，解释清楚。匈牙利使用同S2原相似度，不与代表概率相乘。几何一致性增加一次预RANSAC，最终RANSAC原样保留，不能称零额外成本；本轮没有生产时延结论。

所有非Oracle选择与定位、求解均先于独立GT评测；GT只在Oracle历史日志和离线指标使用。原生产forward与训练保护不改。先24对测试/原输出回归，再952冻结推理，不按结果调整3px或其他阈值。

## 运行（zzvr）

```bash
cd /mnt/sda/zhushihao/ZipMatch
export PYTHONPATH=.
export OMP_NUM_THREADS=4
export CUDA_VISIBLE_DEVICES=GPU-cb2b0088-8405-6617-efa1-a749f688608a
PY=/mnt/sda/zhushihao/Semantically-Guided-Lightweight-Matching/.venv/bin/python
$PY -m pytest -q
$PY scripts/ablate_member_selection.py check24 --output /tmp/member-ablation-check24-new
$PY scripts/ablate_member_selection.py full952 --output /tmp/member-ablation-full952-new
```

每个输出目录须不存在。依赖既有scipy1.15.3/Torch2.11+cu128/OpenCV5，无下载。日志保留每个方法成员ID、分数、共同定位前后点、几何内点/状态/矩阵、预筛选的完整估计；与历史固定S2/原边逐项相同断言，全部参数buffer冻结。统计按已核验238个分发512父图分组配对bootstrap2000次，原始卫星scene独立性未知；失败保留952分母，SR@5是固定可见probe RMSE严格<5px，非点级正确率。报告含同一样本改善/恶化数、点数、RMSE分位数。

## Review

- sglm/member_selection_ablation.py：仅无GT匈牙利与粗点几何筛选；dummy/禁止边/排序/预算、失败空集。
- scripts/ablate_member_selection.py：原B捕获→零差异回归→非GT四组/辅助组→离线指标→Oracle审计缓存；不改变旧入口。
- configs/member_selection_ablation_v1.json：固定选择目标、筛选协议、原hash与预算。
- tests/test_member_selection_ablation.py：全局最优人工例、禁止边/拒配、矩形/并列/预算、粗RANSAC/空失败、不读GT、随机3×3与穷举目标一致。

本轮结论只适用于固定S2和具体粗点RANSAC规则；单个规则失败不证明所有几何一致性或匈牙利无效。完成消融后停止，生产B保持原实现。


## 离线复核与汇总

```bash
PYTHONPATH=. $PY reports/member_selection_ablation_v1/summarize.py --input /tmp/member-ablation-full952-new --history reports/b_loss_diagnosis_v1 --output /tmp/member-ablation-delivery-new/summary
```

该统计器从保存的边和成员ID重算匈牙利、粗RANSAC筛选和最终RANSAC，精确复核Oracle历史缓存；不加载网络、不调阈值。输出逐样本CSV、配对父图区间及report.md。本交付的plot.py只画已保存聚合结果；图中Oracle明确为GT-assisted。

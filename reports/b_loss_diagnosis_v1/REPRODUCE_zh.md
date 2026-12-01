# B阶段损失诊断：运行与Review

本轮冻结基座199fb54，只添加GT-free观察器、离线GT诊断、日志重算/报告/可视化与测试。未修改生产B算法或运行阈值，未训练，未加入语义，未做工程加速。实际诊断运行提交写在每个日志和provenance.json中；不将交付结果提交冒称运行版本。

## 运行（zzvr）

```bash
cd /mnt/sda/zhushihao/ZipMatch
export PYTHONPATH=.
export OMP_NUM_THREADS=4
export CUDA_VISIBLE_DEVICES=GPU-cb2b0088-8405-6617-efa1-a749f688608a
PY=/mnt/sda/zhushihao/Semantically-Guided-Lightweight-Matching/.venv/bin/python
$PY -m pytest -q
$PY scripts/diagnose_b_loss.py check24 --output /tmp/bdiag-check24-new
$PY scripts/report_b_loss.py --input /tmp/bdiag-check24-new --output /tmp/bdiag-check24-summary-new
$PY scripts/diagnose_b_loss.py full952 --output /tmp/bdiag-full952-new
$PY scripts/report_b_loss.py --input /tmp/bdiag-full952-new --output /tmp/bdiag-summary-new
$PY scripts/render_b_loss.py --logs /tmp/bdiag-full952-new --summary /tmp/bdiag-summary-new --output /tmp/bdiag-figures-new
```

输出目录必须不存在，不覆盖历史。使用既有Torch2.11/cu128、OpenCV5、matplotlib环境和T05 checkpoint（无下载）。资源只有冻结推理及小矩阵/统计重放，时间不作为生产延迟。模型/输入/权重及952对顺序与历史SHA逐项核验；全部参数/BN buffer运行前后精确相同。24对额外逐项比较观察器开/关；全952比较生产预测与历史的点、ID、所有分数、身份、预算及几何。

## 坐标、集合与阶段

详细定义及执行前审计见B_LOSS_DIAGNOSIS_AUDIT_zh.md。G不随算法输出改变：光学stride8中心经dataset float32 A_forward（光学→augSAR）投影，保持原生256，无crop/resize/padding；闭区间[0,255]视野，floor((xy+.5)/8)量化，双侧coarse有效区域。排除原因互斥先后：无效源→非有限→视野外→量化越界→目标无效。每源一个目标，多源可量化同一目标；计去重成员对，不删掉多对一以凑一对一分母。目标分桶边界位于16k-.5，最小轴向距离用于离线分层。名义命中不是物理精度，也不是SR上界。

S1=原概率/互选/no-match解码候选；S2=E/C接纳域；S3=局部互NN且finite、分数/零范数检查前；S4=分数/零范数、去重冲突、P/F后；S5=原LocalCorrelation有效输出；S6=原几何。H1/H2用支持域成员笛卡尔积覆盖G，H3/H4使用唯一成员对交集；非嵌套输出单独记录并验收失败。S3内部位于原函数中，独立复算须精确得到原S4才能报告。重复记录删除≠唯一对应丢失。

连续残差用实际source/coarse_target/refined_target与float32真值矩阵转float64运算；精化只修目标。配对报告all attempted、all valid、nominal正确子集；改善容差1e-6px，严格<3/<5点级通过率不同于固定probe的配准SR。离线残差日志重算atol1e-10/rtol0，所有生产输出/ID/score/阶段集合/预算断言零容差。

## GT辅助重放（全部不可部署，单独标记）

- B_diag_member_selection：固定生产S2和原全部局部比较，按粗连续GT残差升序、原相似度降序、成员ID贪心一对一，保留非负/非零过滤。实际点数≤正常B的S4点数，不注入连续GT目标坐标。可同时改变正确召回、纯度和空间分布，不将结果单归因召回。
- B_diag_candidate_selection：固定2×2分区、原描述子，G给出含正确成员的域；按域中唯一G数降序、粗残差均值升序、ID贪心覆盖，源/目标域均最多一次。域数≤正常B实际S2，比较数≤正常B实际C；P/F上限再收紧至正常B实际S4。有意替换原top1/no-match/阈值/互选决策，保留双侧基数冲突约束；不是全局最优也不是严格上界。下游原成员互NN、原精定位及几何不变。
- B_diag_candidate_and_member：在相同辅助候选上做辅助成员选择，诊断交互，不能把各SR增量相加。

域内排序使用真实原成员坐标，真值连续坐标仅算残差和排序，不进定位/估计。候选全G域的局部排名仅为旁路机制探针，包含未被生产选中的域，不能计作生产搜索或性能。日志保留所有辅助域/实际比较/点和budget audit。

## 独立复核与统计

report_b_loss.py只读gzip日志，不加载图像/网络/特征缓存：重算G、所有H、正常局部互NN/过滤、两类辅助贪心选择、实际预算、连续残差和原RANSAC；逐样本核对原矩阵/内点。输出逐样本指标、阶段及分组分布、micro和macro、SR3/5四格表、A1可用成员来源追踪、分层和配对父图bootstrap。主要A1可用标准为连续残差<3px，同时报<5px。禁止浮点点坐标全等代替成员ID追踪。

父图映射由metadata_finalize_v1/dataset_manifest_parent_status_v1.jsonl校验SHA，952条双侧样本SHA一致且状态verified，238个分发512父图（4子图/父图）；2000次固定seed配对cluster bootstrap。父图是内容来源不是卫星scene，上级scene相关性仍未知，置信区间不能解释为排除了所有相关性或因果证据。

可视化仅绘制实际预测点及GT投影的坐标残差、阶段柱状图，不导出源数据图像。颜色<3、3–5、≥5px；所有GT辅助面板明确标记。案例按声明条件取最小样本index，不根据画面美观挑选。

## Review顺序

1. sglm/b_loss_diagnosis.py：capture_stages不读GT且只返回原对象；replay_local_selection使用同样bmm分组/精度；filter_records逐步记录原因；stage_sets使用去重集合。
2. sglm/b_loss_offline.py：nominal_grid、localized_to_log、mechanisms、greedy_candidate_diagnosis、greedy_member_diagnosis和run_auxiliary是唯一GT决策区；都不被生产入口导入。
3. scripts/diagnose_b_loss.py：固定来源校验→无GT生产预测/求解→GT第一次读取→辅助离线重放→日志；逐样本历史回归/原状态冻结。
4. scripts/report_b_loss.py：独立日志重算、macro/micro、四格表、父图配对区间、A1对应追踪。
5. scripts/render_b_loss.py：纯坐标可视化；不把带诊断耗时当生产测速。
6. tests/test_b_loss_diagnosis.py：正确域缺失/互选错配/冲突/预算/重复/空/精化改善恶化/辅助预算/生产拒GT/日志无副作用。

已有冻结压缩、候选、恢复、定位、几何源码均不变，新的推理训练入口不存在。完成诊断后等待研究选择，不自动实现建议。


## 本交付补充表与报告重建

在已完成上述full952和summary后，从仓库根目录运行（不读取网络或新权重）：

```bash
PYTHONPATH=. $PY reports/b_loss_diagnosis_v1/extend_summary.py --logs reports/b_loss_diagnosis_v1/full952 --output reports/b_loss_diagnosis_v1/summary
$PY reports/b_loss_diagnosis_v1/write_report.py
$PY reports/b_loss_diagnosis_v1/plot_summary.py
```

extend_summary额外复核A1 identity阶段集合，并生成分组来源追踪、连续残差精度、辅助交互及逐对精化/几何表。package_results.py是本地工作区打包校验器，依赖outputs目录旁的implementation镜像；服务器上复算实验无需运行它。所有文件含SHA清单，图像只是坐标诊断，无数据原图。

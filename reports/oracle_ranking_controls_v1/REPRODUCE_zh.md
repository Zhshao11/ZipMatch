# Oracle排序与一对一约束对照 E0–E3

起点917ce60477bf2e1947c33ac66c149a9bd5152d09，工作区干净；新分支codex/oracle-ranking-controls-v1。只新增实验入口，不修改生产B、训练保护或历史结果。

## 对照及严格公平性

固定B原S2支持域及全部原始成员边、原描述子/细特征、权重、预处理、坐标、共同LocalCorrelation与最终仿射RANSAC；固定952顺序/seed20261125，先24门禁再952。共同名额K_i取每个样本E0实际S4点数，不是全数据统一K。四组实际选择数必须**精确等于K_i**；任一不足则整次实验报错停止，不静默用更少点数，不补造/复制成员边。

- E0：原局部双向互NN及原过滤，保留旧结果零差异。
- E1（GT辅助）：按候选粗网格点的真值连续残差升序、原相似度降序、成员ID/代表ID排序；取前K_i。**允许同一源点多次出现，也允许同一目标点多次出现；同一源—目标成员边只能出现一次**。不使用3/5px筛选阈值。
- E2（GT辅助）：与E1相同的误差排序，但贪心一对一，满K_i停止；逐成员、精定位点、估计矩阵/内点和SR复现既有B_diag_member_selection的81.83%。
- E3（无GT）：按原成员描述子相似度降序、源ID、目标ID、代表ID排序，贪心一对一；取满K_i，非负/非零范数原过滤不变；函数不接收GT。不同于匈牙利全局和目标，不把代表概率乘进分数。

E1/E2只改变端点唯一性约束，但因此选择出的成员集合与空间分布也会改变，不能把最终SR差异归为“重复权重”一个因素。E0/E3同时改变互NN准入和排序过程，因此不是只改一个排序tie-break。E3与E2比较具有相同一对一/点数约束，选择依据分别为描述子和GT误差。

GT辅助使用真实粗网格中心(8x+3.5,8y+3.5)误差||A_gt x-y||，不输入连续GT目标坐标到精定位/几何。E0/E3选择代码不读GT；E1/E2明确独立诊断命名，不是部署收益或理论上界。

## 成员质量（精定位前主指标）

沿用历史固定G：有效原光学网格经名义仿射到有效SAR格子，floor((xy+.5)/8)量化，每源一个目标，允许多个源量化同一目标。全952 G总数857239、S2覆盖G总数105012。这不是物理稠密真值，也不是SR上界。

令Q为选择的唯一成员对集合：

- Purity=|Q∩G|/|Q|；重复源/目标不等于重复边，不重复计同一正确成员对。
- Recall_global=|Q∩G|/|G|，固定全G分母；另报Recall_within_S2=|Q∩G|/|G∩S2可搜索边|，不能把后者当全局召回。
- 选择质量的粗几何误差：实际成员中心的连续残差分布，保存所有值和中位/P90/均值、<3/<5点级通过率；对全部选择及名义正确子集分别统计。
- 空间覆盖：源/目标分开，对端点先去重，记录凸包占256图像像素中心范围[0,255]²面积、4×4网格占用、bbox跨度、PCA比/近共线。至少分别报告全部点、名义正确点，并额外报告连续粗残差<3/<5px子集；无效/空集保留count，比例分母0=null。不能将重复点数量当成覆盖。
- 重复：源/目标唯一数、发生复用的端点数、额外复用槽位K_i-unique、复用比例、最大multiplicity及分布。

最后同一冻结后端得到SR3/SR5和几何状态；所有失败保留952分母。SR@5按既有固定可见probe变换RMSE严格<5px定义，和点级误差不同。源/目标coverage的主表均为粗成员坐标，精定位后覆盖另存geometry字段，避免混淆。

汇总同时报micro、逐对macro/中位/P10/P90；238个已核验512分发父图、4patch/父图，配对cluster bootstrap2000次、固定seed。未知上级scene相关性仍存在，不宣称因果或完全独立显著。

## 运行和复核（zzvr）

```bash
cd /mnt/sda/zhushihao/ZipMatch
export PYTHONPATH=.
export OMP_NUM_THREADS=4
export CUDA_VISIBLE_DEVICES=GPU-cb2b0088-8405-6617-efa1-a749f688608a
PY=/mnt/sda/zhushihao/Semantically-Guided-Lightweight-Matching/.venv/bin/python
$PY -m pytest -q
$PY scripts/ablate_oracle_ranking.py check24 --output /tmp/oracle-ranking-check24-new
$PY scripts/ablate_oracle_ranking.py full952 --output /tmp/oracle-ranking-full952-new
```

输出目录必须不存在。沿用原Torch2.11/cu128、OpenCV5、NumPy环境，无下载。每样本保存选边/原分数/成员ID、G及S2可搜索G、精定位前后坐标和残差、质量、覆盖、复用、实际共同名额、最终RANSAC及来源SHA。记录实际运行提交，区分后续结果提交；全部生产源码hash与权重/清单校验，参数及BN buffer前后零变化。不能把实验旁路耗时当生产时延。

代码Review：sglm/oracle_ranking_controls.py的E1/E3排序及member_quality；scripts/ablate_oracle_ranking.py的先无GT生产/E3、再GT诊断及严格共同名额；tests/test_oracle_ranking_controls.py的端点重复/唯一边、排序/一对一、Purity/两种Recall分母、去重coverage、空/不足名额。旧算法文件未改。

## 保存日志的离线质量重算

```bash
PYTHONPATH=. $PY reports/oracle_ranking_controls_v1/summarize.py --input /tmp/oracle-ranking-full952-new --history reports/b_loss_diagnosis_v1 --output /tmp/oracle-ranking-delivery-new/summary
```

统计器不加载网络/特征，只读选边、G、坐标、分数与旧历史日志，复核共同名额、全部质量/覆盖、E0/E2回归与最终RANSAC。数据与来源必须可读取；数值和质量审计零容差（序列化字典key先规范化，粗残差与坐标一致性atol1e-10/rtol0）。所有失败保留分母。

plot.py和interpret.py以脚本所在结果目录为根：将full952和summary放在同级后，先运行plot.py，再运行interpret.py（后者给统计器生成的report.md增加解读和案例引用，应在重建基础报告之后调用）。热图显示逐对去重且归一化的正确端点空间质量，不当作覆盖率；coverage数值另表给出。package.py是本地镜像工作区打包器，服务器复现实验不必运行。

# 冻结B诊断 Review导航

记录运行提交：15980788f570867790b80457cdfe91042ea51dcb。生产基座：199fb54ca94bb90786d63a71a724c3d01ccb3205。生产代码文件未编辑，所有变更都是新增诊断/结果文件。

| 仓库路径:行 | 审核重点 |
| --- | --- |
| sglm/b_loss_diagnosis.py:15 | 临时捕获函数引用，调用原函数一次、返回同一对象；无GT，无并发服务承诺 |
| sglm/b_loss_diagnosis.py:43 | 局部互选后的分数/零范数、重复、冲突和P/F细分 |
| sglm/b_loss_diagnosis.py:68 | 原bmm形状/精度/顺序复算，保存全部域内边及S3 |
| sglm/b_loss_diagnosis.py:113 | 原S4的ID、来源关联ID、分数逐位等价断言 |
| sglm/b_loss_diagnosis.py:135 | 去重G与H1–H4，异常越级输出单列，零分母=null |
| sglm/b_loss_offline.py:17 | 历史名义网格、互斥排除与多源目标量化 |
| sglm/b_loss_offline.py:66 | 同成员来源的精定位前后残差、分层、无效数 |
| sglm/b_loss_offline.py:82 | 原GT残差内点与生产RANSAC内点分开、正确点覆盖 |
| sglm/b_loss_offline.py:135 | 辅助候选：G覆盖贪心、每源/目标域最多1、实际E/C |
| sglm/b_loss_offline.py:152 | 辅助成员：真实网格粗残差排序、一对一、实际点数cap |
| sglm/b_loss_offline.py:176 | 唯一GT辅助执行入口；原共同精定位/原几何；不注入GT连续目标坐标 |
| sglm/b_loss_offline.py:224 | 正确域代表排名、生产排除原因、域内排名/分区边界/一致性/扇出 |
| sglm/b_loss_offline.py:266 | A1连续可用点沿粗成员ID追踪，而非浮点点相等 |
| scripts/diagnose_b_loss.py:41 | 来源hash/权重/顺序/父图校验→生产预测与拟合→首次诊断GT读取→辅助重放 |
| scripts/report_b_loss.py:32 | 不加载模型或数据图像，日志独立重算G/集合/筛选/贪心/预算/残差/原RANSAC |
| scripts/report_b_loss.py:107 | 238个核验512父图上的配对bootstrap，固定2000次 |
| scripts/render_b_loss.py | 只绘制真实输出坐标与GT残差，不导出源数据图像 |
| tests/test_b_loss_diagnosis.py | 12项边界/预算/副作用/生产拒GT测试，保留旧测试 |

重点注意：

- H中的“正确”只是原合成变换量化网格命中；连续几何内点和最终SR分别报告。
- S3定义在finite互NN之后、分数/零范数过滤之前，与原实现内联次序一一对应。
- 全部GT辅助路径只从独立offline模块调用；生产forward签名不接收GT，也未被修改。
- 辅助候选有意替换概率top1/no-match/阈值/互选的决策，保持双侧基数冲突和不增加实际预算；不能声称其满足原评分决策或可部署。
- 辅助成员仍有原非负/非零过滤，不通过只输出GT目标的连续坐标造结果；网格粗坐标进同一个冻结精定位头。
- 三个辅助实验均≤该样本正常B实际域数、实际比较量和实际S4点数，不只是≤1024/16384全局上限。
- 报告中的区间按已核验分发512父图聚类；不假设未知卫星scene彼此独立，不把GT辅助区间当方法有效性证明。
- extend_summary.py/write_report.py只读取已保存结果产生交付表格/文字，不参与生产或GT辅助推理。

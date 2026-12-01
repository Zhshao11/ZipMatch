# Review导航

实际运行提交7ef3d62efec453228d3249a5c8d196957ee060a0，起点917ce60477bf2e1947c33ac66c149a9bd5152d09。只增加5个实验文件，原生产算法未改。

- sglm/oracle_ranking_controls.py：unique_eligible_edges禁止重复边；E1误差排序允许双侧端点复用；E3只读描述子分数，贪心一对一；member_quality在精定位前计算Q∩G、固定两种Recall、去重空间支持和误差。
- scripts/ablate_oracle_ranking.py：原B/无GT E3先执行；再独立GT辅助E1/E2；同一K_i要求精确相等，任何不足停止；E0和E2逐成员、定位、几何与历史零差异。
- tests/test_oracle_ranking_controls.py：6项覆盖E1双侧复用/唯一边、同GT排序E1/E2不同约束、E3无GT排序、一对一、两种Recall分母、唯一端点空间覆盖、空与名额不足。
- reports/oracle_ranking_controls_v1/summarize.py：独立重算全部选边、质量、空间覆盖和最终RANSAC；micro/macro、238父图配对区间和成功失败分组。JSON序列化将重复次数直方图的整数key转为字符串，审计先做JSON规范化，未放宽任何数值容差。
- interpret.py：只读日志追踪E1/E2共享和独有边，比较换入/换出误差；不改选边，不含新超参。
- plot.py：SR/纯度/正确点凸包、CDF、逐对归一化正确端点热图和E1/E2成功失败两个方向案例。

关键口径：

E1的重复是源/目标端点复用，不是同一边反复塞进名额。四组实际名额每样本严格相同，非只有最大预算相同；本次最终有效点数也相同。E1/E2都未使用3/5px阈值筛选成员，G只参与评价。主质量和coverage均为精定位前，coverage先对各侧端点去重。全部点凸包可能由错误点撑大，因此必须查看名义正确点及连续GT3/5子集。

Oracle高SR不意味着全部成员正确。E1/E2正确点覆盖几乎相同，不能以E2全部点覆盖更广推断几何更好。重复、多对一量化、误差尾部和最终RANSAC互相影响，本次没有进一步拆开单一中介机制。辅助GT结果与无GT生产性能分开标注。

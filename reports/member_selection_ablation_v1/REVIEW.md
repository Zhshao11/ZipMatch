# Review导航

运行提交f1e6b11d1a2feb0ec17c86046c7d5118310494c5；基座05272f889c9f682115981a9293f71f8597bb2c34。生产文件未改，仅新增加五个实验代码/配置/测试/说明文件。

- sglm/member_selection_ablation.py:8：匈牙利全局原始相似度和目标、排序ID、禁止边、dummy拒配与共享P/F。
- sglm/member_selection_ablation.py:29：用户确认的精定位前粗点全仿射RANSAC筛选；失败空集，不回退、不修坐标，不接收GT。
- scripts/ablate_member_selection.py:26：固定来源校验、既有B零差异、固定S2允许边、四组非GT重放、额外同点数截断及独立GT评价。
- scripts/ablate_member_selection.py：Oracle精确复用上轮B_diag_member_selection，最多正常B实际点数，保存原运行提交1598078。
- tests/test_member_selection_ablation.py：7项测试，其中20个随机3×3问题与全部部分匹配穷举目标比较（1e-12容差）；其他ID、估计/历史回归零容差。
- reports/member_selection_ablation_v1/summarize.py：独立日志复算、952失败分母、点级GT5与配准SR分开、238父图配对bootstrap、原始结果SHA。

审查时注意：主匈牙利保持P/F=1024，实际点数高于双向；Oracle沿用更紧的双向实际cap。辅助同点数结果是匈牙利后截断，不是基数约束最优匈牙利。全局匹配范围仅为原S2图；由于代表域一对一，图是互不相交小域，不能将本次算法理解成无界全图描述子匹配。

粗RANSAC拟合残差小不等于GT几何正确。本次3px为用户确认的固定规则，未根据结果调阈值；Oracle依赖真值，不是实际改进或严格上界。

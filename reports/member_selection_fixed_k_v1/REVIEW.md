# Review导航：精确固定K部分匹配

正式实验/测速运行提交1ea445604c5467bc72c5a7d90b7327942c936008；后续c88c0481d5fbfea16984b03c9a6457bfbb43f8bc仅添加GT隔离测试，不改变功能。实际起点496e3eda9f257e9c1d2c0574232355fc842438c8，保留05272f8以后所有实验。默认生产B文件未改。

| 位置 | 审查重点 |
| --- | --- |
| sglm/fixed_k_matching.py:34 | K/ID/重复/非有限严格校验；负分不被删 |
| sglm/fixed_k_matching.py:45 | as_integer_ratio无损二进制整数编码，非量化；审计整数分子 |
| sglm/fixed_k_matching.py:62 | 按真实成员端点构连通分量，跨域共享必须合并 |
| sglm/fixed_k_matching.py:80 | ≤4×4分量穷举各基数精确最优；超界显式拒绝 |
| sglm/fixed_k_matching.py:99 | 全局精确K DP、确定性并列、原记录/score输出；不是各域选满或全匹配截断 |
| sglm/fixed_k_inference.py:18 | 保留原B这次局部bmm，不重复算特征；原score/域/association搬运及norm审计 |
| sglm/fixed_k_inference.py:48 | 原B可行集合包含、双侧一对一、同边分数精确一致 |
| sglm/fixed_k_inference.py:60 | 原score dtype和来源回传；不会再被旧互选筛一次 |
| sglm/fixed_k_inference.py:73 | 显式实验上下文，现场运行B得到K；旧默认路径未动；研究进程不承诺并发服务 |
| scripts/member_selection_fixed_k.py:47 | 历史有效mask/成员域/ID/score审计，50条负分仍进E |
| scripts/member_selection_fixed_k.py:65 | 精确K、可行下界、每分量/每域名额变化和目标差 |
| scripts/member_selection_fixed_k.py:87 | 952缓存审计，异常写pair ID与原因并阻塞，非部署时间 |
| scripts/member_selection_fixed_k.py:100 | smoke/24/952真实输入，先推理与拟合后GT评测，历史零差异 |
| scripts/member_selection_fixed_k.py:141 | 单模型独占GPU完整计时、现场K/搬运/solver、Python内存独立profile |
| tests/test_fixed_k_matching.py | 12项暴力/负分/容量/禁边/截断反例/跨域/确定性/坐标与旧模式回归 |
| tests/test_fixed_k_truth_isolation.py | 改变/移除评价真值只改变评价，不改变固定K选择或精确目标 |
| reports/member_selection_fixed_k_v1/summarize.py | 独立再求全部固定K与原RANSAC，逐对实际正确/错误数、覆盖、父图配对统计 |
| reports/member_selection_fixed_k_v1/extend.py | 相同成员对的精定位输出逐值对照，域基数变化直方图 |

必须区分：

- 精确目标的整数分子是内部原浮点目标等价表示，不作为匹配score；下游仍原bmm数值。
- E覆盖原S2所有有效finite非零描述子边，包括50条负分；原mutual/非负准入仅用于生成B与K，不用来缩窄E。
- 精确入口K与精定位有效输出/几何score过滤不同；实际后续删除单列，不补点。本次恰好均未删除，不把这一数据现象当一般保证。
- 同一成员对89018条在新旧所有定位字段逐值相同；最终RANSAC输入集合改变，不能归咎几何代码被修改。
- 主延迟计入先运行正常B恢复获得K，cache audit仅诊断，tracemalloc仅selector Python分配；VmRSS和ru_maxrss是不同内核统计，不能互相替代或当纯选择器峰值。
- 该952清单已参与多轮研究，是开发评价材料；没有新独立测试集或新颖性/部署保证。

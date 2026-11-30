# Code review导航

实际运行代码固定于 `6fc7e2da7004dd1ed022a866e83896b6346e808e`。旧骨干、v1/v2关联、identity localize、训练桥、RANSAC源码无修改。所有新增文件及坐标/数据流说明见报告与REPRODUCE。

| 入口（仓库路径:行） | 重点 |
| --- | --- |
| sglm/m1/minimal_pipeline.py:15 | 四路径包装；冻结状态、train/matching_loss保护 |
| sglm/m1/minimal_pipeline.py:34 | 无GT forward；逐侧身份与实际输入hash；batch1原生256限制 |
| sglm/m1/minimal_bucket.py:20 | 认证模式、掩码、成员≤4、batch局部CSR及strict覆盖 |
| sglm/m1/minimal_bucket.py:86 | 固定顺序2×2均值、空桶、近零回退、CSR和阶段计时 |
| sglm/m1/recovery.py:42 | k_rep/E/C预算；完整支持域接纳、稳定置信度/ID排序 |
| sglm/m1/recovery.py:77 | 原始描述子局部≤4×4互NN；并列、拒配、冲突及P/F |
| sglm/m1/recovery.py:140 | 成员ID经各自网格宽度转坐标，不从锚点反推ID |
| sglm/m1/recovery.py:147 | 双路径共用原LocalCorrelation，细步长2和原有效窗口 |
| scripts/minimal_compress_recover.py:56 | checkpoint/数据计划/保护源码SHA和固定配置检查 |
| scripts/minimal_compress_recover.py:93 | CPU图像至预测/固定RANSAC边界，无GT |
| scripts/minimal_compress_recover.py:114 | 预测完成后的离线名义仿射网格覆盖诊断 |
| scripts/minimal_compress_recover.py:167 | 原952清单，全失败分母、A0/A1及历史零差异断言 |
| scripts/minimal_compress_recover.py:221 | 新进程单模型、独占GPU、预热/同步/峰值、分阶段等价性 |
| scripts/minimal_compress_recover.py:261 | 文件推理CLI，不读取配准真值 |
| tests/test_minimal_compress_recover.py:37 | 成员覆盖、batch/非整除/不同网格/全无效 |
| tests/test_minimal_compress_recover.py:89 | 代表/成员修改的独立因果检查 |
| tests/test_minimal_compress_recover.py:104 | 代表锚点不冒充成员、错误支持不全局重搜 |
| tests/test_minimal_compress_recover.py:129 | E/C/P/F预算及整域拒绝 |
| tests/test_minimal_compress_recover.py:161 | 冻结状态、B完整相关禁用、旧保护、normal/strict一致 |
| tests/test_minimal_compress_recover.py:193 | crop/resize/padding及非方形坐标往返 |
| tests/test_minimal_compress_recover.py:217 | 全空输出与几何失败仍保留分母 |
| tests/test_minimal_compress_recover.py:235 | CUDA重复20次逐位一致，固定求和顺序 |

重点限制：只有identity与认证2×2推理获准；没有开放其他表示的定位训练。A1/B使用成员相似度做非负过滤，保留代表概率独立字段；不能把A1 score与A0 probability作逐值相等检查。C是不完整锚点诊断，禁止据此评价完整压缩方法。F_max是批量共同精化的点对上限；另记调用数。`member_recovery_retention`历史字段在本次runner定义为输出点数/候选域数，可大于1，不能解释成概率召回率；真实网格命中统计使用support_recall字段。

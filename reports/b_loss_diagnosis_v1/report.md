# B冻结实现的阶段损失诊断

下一轮建议**先做固定候选、固定预算下的域内成员选择对照**，保留当前精定位与几何；同时把总体结论记为**多阶段耦合（F）**。依据并非“哪个阶段丢失最多”：同S2且不增加点数的GT辅助成员选择带来更大诊断改善，候选辅助也能改善，组合仍进一步提高。本轮没有证明某个可部署恢复算法能实现这些收益，也没有证明压缩器或原描述子是单一主因。

## 冻结范围与版本

基座199fb54ca94bb90786d63a71a724c3d01ccb3205，工作区起始干净；分支codex/b-loss-diagnosis-v1。实际记录运行提交 `15980788f570867790b80457cdfe91042ea51dcb`。本轮新增9个代码/配置/测试/说明文件；生产minimal_bucket、代表关联、recovery、minimal_pipeline、LocalCorrelation、几何/评测源码及全部保护文件SHA保持不变。权重、输入预处理、2×2分桶、阈值、E/C/P/F、原RANSAC、seed与952顺序未变；没有训练、语义或测速重构。

先做固定24对观察器开/关及日志重算门禁，再完整952对A1/B+三个GT辅助离线重放。307 passed、1 skipped（新增12项；skip为既有transformers缺失的teacher测试）。全952对正常输出、分数、ID、身份、预算、估计矩阵/内点与历史逐项零容差一致；所有参数和buffer前后零变化。对应日志的独立几何重放也全部逐矩阵/内点一致。24对还对原始精定位前/后张量开关观察器逐项核对。诊断耗时仅为资源记录，不与历史normal延迟比较。

## 诊断分母与坐标

G是与算法输出无关的名义网格集合。原生256光学stride8中心(8x+3.5,8y+3.5)，用dataset返回的float32 A_forward从光学映射到augmented SAR；无resize/crop/padding；parent_crop_xy仅用于核验父图来源与分组，不将本次patch坐标改成512父图坐标。投影落在[0,255]闭区间，目标格子floor((xy+.5)/8)，双侧coarse有效（原8×8像素mask均值>.999）。不拿SR阈值当量化容差；边界只用floor，无多候选真值扩张。每源恰一个名义目标；多个源可落同一目标，按去重成员对保留，不能为一对一算法删掉这部分分母。

总G=857239，精确复现历史分母；排除/歧义与目标多源计数见 [exclusions_and_removals.json](summary/exclusions_and_removals.json)。无效源→非有限→视野外→量化非法→目标无效是互斥排除顺序；多源共享目标另记，非排除原因。分母0为null，不填0/1。名义对应不是物理对应准确率、不是最终SR上界。

连续残差另外定义为 ||A_gt(x)-y||，使用实际输出点。离线float64运算，A使用同一个float32数据矩阵；日志重算atol1e-10/rtol0。<3/<5px点级通过率与固定16×16可见probe RMSE<3/<5px的配准SR不同。所有配准失败保留952分母，RMSE分位数只含求解成功者。

## 阶段嵌套与损失

S1=原概率/互选/no-match解码候选；S2=E/C整域预算；S3=成员局部互NN且finite、分数/零范数检查前；S4=非负/零范数检查、去重冲突、P/F后；S5=原精定位有效输出；S6=原几何。H1/H2按域笛卡尔积覆盖G，H3/H4按唯一成员ID对相交。952对全部满足H4⊆H3⊆H2⊆H1⊆G，无隐藏越级输出。

| 阶段 | 唯一G成员对 | 占G（micro） | 条件保留 | 本阶段唯一流失 | 每对覆盖均值/中位/P10/P90 |
| --- | --- | --- | --- | --- | --- |
| H1 | 105012 | 12.25% | — | 752227 | 12.21%/11.16%/4.89%/20.97% |
| H2 | 105012 | 12.25% | 100.00% | 0 | 12.21%/11.16%/4.89%/20.97% |
| H3 | 35726 | 4.17% | 34.02% | 69286 | 4.13%/3.48%/1.12%/8.10% |
| H4 | 35726 | 4.17% | 100.00% | 0 | 4.13%/3.48%/1.12%/8.10% |

S3→S4的重复记录、源目标冲突、分数/零范数过滤与P/F逐样本记录，见 [S3_S4_unique_loss_audit.csv](summary/S3_S4_unique_loss_audit.csv)。本轮这些规则没有造成唯一G对应流失；E/C也没有流失，不能据此优先增加硬预算。重复记录删除数和唯一正确对应损失分别核验，没有把删除重复计作召回损失。

域覆盖低与域内选择低同时存在。H2→H3条件保留为34.02%；但名义G的分解不能相加后解释成SR下降。G中的目标多源关系、局部描述子的相似度排名、分区混合和后续几何都可能影响条件保留。

## A1/B配对组与A1可用对应追踪

| SR阈值 | A1成/B成 | A1成/B败 | A1败/B成 | A1败/B败 |
| --- | --- | --- | --- | --- |
| 3 | 109 | 223 | 31 | 589 |
| 5 | 234 | 286 | 57 | 375 |

下表同时按每对计算覆盖和条件保留，再在组内平均，避免多对应图像对完全主导结论：

| 阈值 | 组 | 对数 | H1/G macro | H3/H2 macro | B GT3点均值 | B GT3源凸包均值 |
| --- | --- | --- | --- | --- | --- | --- |
| 3 | A1_success__B_success | 109 | 15.99% | 43.19% | 53.8349 | 0.6179 |
| 3 | A1_success__B_failure | 223 | 12.92% | 37.39% | 35.6906 | 0.4891 |
| 3 | A1_failure__B_success | 31 | 15.96% | 35.92% | 44.5806 | 0.5157 |
| 3 | A1_failure__B_failure | 589 | 11.04% | 28.04% | 20.0034 | 0.2867 |
| 5 | A1_success__B_success | 234 | 15.61% | 39.46% | 46.4957 | 0.5506 |
| 5 | A1_success__B_failure | 286 | 12.27% | 34.33% | 29.9021 | 0.4293 |
| 5 | A1_failure__B_success | 57 | 13.22% | 31.67% | 29.5088 | 0.4051 |
| 5 | A1_failure__B_failure | 375 | 9.88% | 26.19% | 15.6720 | 0.2308 |

“A1成功/B失败”在3px为223对、5px为286对；在5px这一组，固定候选辅助成员选择恢复了245对配准成功，辅助候选选择恢复187对，组合恢复250对。完整组内辅助GT3数量、源凸包与RMSE配对变化见 [auxiliary_effect_by_success_group.json](summary/auxiliary_effect_by_success_group.json)。

A1可用对应按**精定位后连续残差<3px**定义，另报<5px敏感性，均不要求名义G命中。使用粗成员来源ID跟踪到B，不用浮点坐标相等判断身份：

| A1连续可用阈值 | 类别 | 唯一成员来源对数 | 占全部可用 |
| --- | --- | --- | --- |
| 3 | retained_geometry_not_success | 12969 | 23.10% |
| 3 | support_not_decoded | 38211 | 68.07% |
| 3 | retained_geometry_success | 4947 | 8.81% |
| 3 | retained_refinement_worsened_beyond_threshold | 3 | 0.01% |
| 3 | retained_but_residual_above_threshold | 3 | 0.01% |
| 5 | retained_geometry_not_success | 17229 | 18.42% |
| 5 | support_not_decoded | 62743 | 67.07% |
| 5 | retained_geometry_success | 13574 | 14.51% |
| 5 | retained_but_residual_above_threshold | 2 | 0.00% |
| 5 | retained_refinement_worsened_beyond_threshold | 1 | 0.00% |

主要3px可用集合共56133个成员来源点对（非影像对），其中B保留且有精定位记录17922对，前后残差与A1逐位一致者14791对。来源相同的成员在共用冻结精定位中通常给出相同结果；被B丢掉的A1对应不能通过直接加强同一个精定位头凭空找回。未逐位一致的连续残差差值最大绝对值为0.0289px，详见 [retained_identity_precision.json](summary/retained_identity_precision.json)；A1/B点数改变导致精定位算子batch形状不同，BF16数值差异是解释假设，未通过改变精度另做因果验证。旧路径与历史回归仍逐位，不放宽回归容差掩盖。要区分：域内辅助可以从固定候选中获得新的有用对应，却不等于找回A1已经可用而被B候选丢掉的那批对应；A1来源追踪支持候选选择也是关键问题，不能只看真值辅助成员选择的SR增量定单一主因。分组追踪见 [A1_usable_group_tracking.json](summary/A1_usable_group_tracking.json) 与逐对CSV。

“retained_geometry_not_success”表示该图像对在相应SR阈值未成功，**不等于仿射求解器报错**；未保留、超阈值和精定位无效分别命名。

## 共同精定位与几何

源点固定、只修正目标侧，原SAR7×7/stride2/±6px窗口和冻结参数不变。下表按同一成员来源配对（池化点级统计），改善/恶化容差1e-6px：

| 路径 | 集合 | 点数 | 改善/恶化/不变/无效 | 前中位/P90 | 后中位/P90 | 点级<3px | 点级<5px |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A1 | all_valid_output | 259612 | 166187/93424/1/0 | 8.1116/78.1331 | 7.6580/77.6831 | 15.00%→21.62% | 31.94%→36.03% |
| A1 | nominal_correct_valid_output | 72506 | 46189/26317/0/0 | 2.8797/4.2082 | 2.1985/4.0861 | 53.72%→69.59% | 98.54%→97.39% |
| B | all_valid_output | 150147 | 97579/52568/0/0 | 8.9475/76.9837 | 8.4253/76.5197 | 12.07%→17.98% | 27.77%→32.43% |
| B | nominal_correct_valid_output | 35726 | 21939/13787/0/0 | 2.9750/4.2840 | 2.3980/4.1977 | 50.73%→65.47% | 98.23%→96.83% |

B名义正确成员中约38.59%在精化后残差恶化；点级<5px从98.23%降至96.83%，同时<3px从50.73%升至65.47%。因此精定位并非无问题，但整体有改善、A1同样存在恶化，当前不能把它判为压缩特有的首要瓶颈。

每对中位/P90与通过率变化分布、粗残差[0,3)、[3,5)、[5,8)、[8,16)、[16,32)、≥32px分层均单列，见 [refinement_summary.json](summary/refinement_summary.json)、[per_pair_refinement.csv](summary/per_pair_refinement.csv) 及 [refinement_macro_distributions.json](summary/refinement_macro_distributions.json)。invalid单列在attempted集合，不能将输出集合的0无效误解为从未检查失败。

几何输入的GT残差内点和生产RANSAC内点是不同概念。[per_pair_geometry.csv](summary/per_pair_geometry.csv)保存GT3/GT5数量及比例、RANSAC数量及比例、交集、源/目标及GT3点的凸包/近共线、求解状态。正常A1/B均952/952求解有效，B的主要问题是配准质量低于阈值，不是大量求解失败；即使GT3点数量较多也不能仅据数量归咎估计器，必须同时看正确点空间分布与残差结构。

## 同实际预算的GT辅助结果

全部以下 `B_diag_*` 仅是**真值辅助离线诊断**，不计入正常B性能，不是可部署收益、严格上界或全局最优。

| 路径 | SR@3 / SR@5 | RMSE中位/P90 px | 求解/失败/总数 | 平均输出点数 | 名义正确成员 |
| --- | --- | --- | --- | --- | --- |
| A1 | 34.87% / 54.62% | 4.3649/12.8860 | 952/0/952 | 272.7017 | 72506 |
| B | 14.71% / 30.57% | 7.7393/20.0161 | 952/0/952 | 157.7174 | 35726 |
| B_diag_member_selection | 61.34% / 81.83% | 2.5139/7.3376 | 952/0/952 | 157.7174 | 100082 |
| B_diag_candidate_selection | 36.45% / 62.08% | 3.9760/8.7423 | 952/0/952 | 142.3834 | 63280 |
| B_diag_candidate_and_member | 79.52% / 89.39% | 1.5351/5.1697 | 952/0/952 | 157.7174 | 150113 |

- member_selection：S2完全固定、原比较范围完全固定；粗GT残差升序、原成员相似度降序、ID排序贪心一对一，非负/非零原过滤不变。送入共同精定位的是**真实成员网格坐标**，从不传入连续GT目标。点数≤正常B实际S4；不按GT阈值只留下“好点”，但排序及一对一会同时影响召回、纯度和分布。
- candidate_selection：分区、代表/成员特征及权重不变；含G的域按唯一覆盖数降序、域内名义粗残差均值升序、ID贪心，每源/目标域最多一次，保持双侧候选基数冲突。它有意替代原概率top1/no-match/阈值/互选决策；并非在原已解码候选里重新排序。域数和比较量≤正常B实际S2/C，P/F再收紧到正常B实际S4；下游仍原成员互NN。
- candidate_and_member：相同辅助候选再换辅助成员选择，用于观察交互；不能把两个单独实验的SR增量相加归因。

| 诊断 | 域数均值/最大 | 比较数均值/最大 | 精定位点均值/最大 | 实际预算违约 |
| --- | --- | --- | --- | --- |
| B_diag_member_selection | 83.6324/146 | 1321.3739/2312 | 157.7174/317 | 0 |
| B_diag_candidate_selection | 83.4244/146 | 1313.5504/2300 | 142.3834/287 | 0 |
| B_diag_candidate_and_member | 83.4244/146 | 1313.5504/2300 | 157.7174/317 | 0 |

2856个“样本×诊断”预算审计全部通过。每对实际域、比较量、精定位点上限均与其自身正常B比较，不用全局最大预算掩盖增加开销。输出数量可能少于正常B；同时报告召回、纯度及空间覆盖，不把变化归给单一因素。每个辅助日志记录仍未恢复的G成员和候选范围外成员；详见 [auxiliary_budget_audit.csv](summary/auxiliary_budget_audit.csv)。

| 诊断（GT辅助） | 相对B ΔSR3 [父图95%区间] pp | 相对B ΔSR5 [父图95%区间] pp | SR5改善/恶化对数 | GT3点/纯度/凸包均值 |
| --- | --- | --- | --- | --- |
| B_diag_member_selection | 46.64 [43.17,50.00] | 51.26 [47.90,54.41] | 502/14 | 66.8981/0.4014/0.5631 |
| B_diag_candidate_selection | 21.74 [18.59,25.11] | 31.51 [27.84,34.98] | 347/47 | 47.9475/0.3203/0.5186 |
| B_diag_candidate_and_member | 64.81 [61.66,67.96] | 58.82 [55.78,61.97] | 578/18 | 122.6817/0.7796/0.6073 |

![阶段损失与真值辅助诊断](summary_figure.png)

区间来自238个经双模态像素核验的分发512父图、每组4patch的配对cluster bootstrap，2000次、seed20261125；不是952独立样本bootstrap。上级卫星scene来源未核验，仍可能跨父图相关；区间只描述本固定验证集的重采样波动，不能作为可部署方法或模块因果的显著性证明。组内配对改善/恶化数量和各图像对原始值均保存。

| 阈值 | 正常分组 | 成员辅助成功 | 候选辅助成功 | 组合成功 | 图像对数 |
| --- | --- | --- | --- | --- | --- |
| 3 | A1_success__B_failure | False | False | False | 18 |
| 3 | A1_success__B_failure | False | False | True | 20 |
| 3 | A1_success__B_failure | False | True | True | 20 |
| 3 | A1_success__B_failure | True | False | False | 20 |
| 3 | A1_success__B_failure | True | False | True | 58 |
| 3 | A1_success__B_failure | True | True | False | 8 |
| 3 | A1_success__B_failure | True | True | True | 79 |
| 5 | A1_success__B_failure | False | False | False | 6 |
| 5 | A1_success__B_failure | False | False | True | 21 |
| 5 | A1_success__B_failure | False | True | True | 14 |
| 5 | A1_success__B_failure | True | False | False | 14 |
| 5 | A1_success__B_failure | True | False | True | 58 |
| 5 | A1_success__B_failure | True | True | False | 16 |
| 5 | A1_success__B_failure | True | True | True | 157 |

固定S2的成员诊断相对B ΔSR5=51.26pp，候选诊断 ΔSR5=31.51pp；组合优于单独诊断，说明两个阶段互相制约。选择与纯度、正确点空间覆盖同时变化，所以不能把GT辅助增益解释成一种实际恢复策略的保证。

## 机制线索：观察、假设与缺口

代表原始相似度排名在有效目标域内降序、并列小ID；另记实际行softmax含no-match排名、正确目标概率、正反top1和阈值条件。实际排除顺序先forward no-match/other top1，再赢家概率，再逆向互选。按G成员计权的排除为：

| 代表决策（按G成员计权） | 数量 | 占G |
| --- | --- | --- |
| production_decoded | 105012 | 12.25% |
| forward_no_match | 137169 | 16.00% |
| other_forward_top1 | 559481 | 65.27% |
| reverse_not_mutual | 55577 | 6.48% |

原始代表排名分布、按唯一域的排除及全部逐成员排名保留在日志和 [mechanism_summary.json](summary/mechanism_summary.json)。原始rank1不必最终被解码，不能把相关分数排名和互选、no-match混为一项。

170645/230989（73.88%）有G的源支持域，其成员落入多个目标支持域；目标域数直方图见机制汇总。这表明固定分区与单候选可能存在需求冲突，但**不自动支持无界top-k**，也不能证明压缩器是主因。

| 因素 | 层 | 图像对 | G数 | 候选H1/G micro / macro | 互选H3/H2 micro / macro |
| --- | --- | --- | --- | --- | --- |
| local_correct_target_rank | 1 | 952 | 444763 | 12.74% / 12.15% | 63.07% / 60.67% |
| local_correct_target_rank | 2 | 952 | 249705 | 12.15% / 12.37% | 0.00% / 0.00% |
| local_correct_target_rank | 3 | 952 | 96290 | 11.36% / 12.60% | 0.00% / 0.00% |
| local_correct_target_rank | 4 | 952 | 66481 | 10.65% / 12.77% | 0.00% / 0.00% |
| source_coherence | 0.5-0.75 | 952 | 133511 | 8.10% / 7.66% | 44.18% / 40.25% |
| source_coherence | 0.75-0.9 | 952 | 473964 | 15.61% / 15.18% | 35.10% / 33.18% |
| source_coherence | >=0.9 | 949 | 249764 | 8.08% / 9.60% | 24.61% / 21.74% |
| source_target_domain_fanout | 1 | 952 | 205293 | 20.63% / 19.46% | 43.04% / 40.09% |
| source_target_domain_fanout | 2 | 951 | 425014 | 11.29% / 11.32% | 30.01% / 28.99% |
| source_target_domain_fanout | 3 | 927 | 71768 | 7.95% / 8.08% | 20.66% / 19.25% |
| source_target_domain_fanout | 4+ | 930 | 155164 | 5.77% / 5.68% | 21.35% / 20.70% |
| source_valid_members | 4 | 952 | 857239 | 12.25% / 12.21% | 34.02% / 32.22% |
| target_boundary_distance_px | 1-2 | 952 | 175382 | 10.88% / 10.84% | 35.40% / 33.36% |
| target_boundary_distance_px | 2-4 | 952 | 268320 | 12.54% / 12.50% | 36.89% / 34.53% |
| target_boundary_distance_px | 4-8 | 952 | 214558 | 15.37% / 15.33% | 30.90% / 29.45% |
| target_boundary_distance_px | <1 | 952 | 198979 | 9.70% / 9.69% | 33.00% / 31.59% |

其他旋转幅度、scale偏离和translation分层见 [mechanism_strata.csv](summary/mechanism_strata.csv)。同时记录micro和每图macro，稀疏层样本量随表给出；未做多重比较的显著性宣称。所有G域的正确成员局部排名是额外离线探针，包含未被生产选中的域，不能算作生产扩搜。

观察是候选与互选均有损失，且同预算两个辅助都能改善；解释假设包括原描述子在小域中相似度排序与几何不一致、均值代表区分性、分区跨桶、一对一解码冲突。尚缺的是不使用GT的受控修改、开发/验证隔离以及分区替换对照。本轮没有改变分区，故不能断言“压缩器导致性能下降”；域内排名不足也不能简单断言“恢复器实现错误”。

## 下一轮最小区分实验及推翻条件

先保持2×2分区、S2候选、原描述子、点数、精定位和几何全部不变，仅比较一个预先确定、**不使用GT**的成员选择替代规则。开发选择与正式验证隔离，主看固定S2下的正确成员连续残差/纯度/空间覆盖及最终SR，而非只看名义命中或点数。之后再在相同成员后端上做等实际预算的候选选择对照，形成可区分的两因素实验。

优先域内选择的理由是固定前段仍有明显改善空间、在A1成/B败组有实际配准恢复且无需先增加搜索/点预算；**总体归因仍为F耦合**。若不使用GT的域内对照不能在相同候选和点数下改善正确点分布及最终SR，或者只有候选对照能稳定恢复A1成/B败样本，就推翻“先恢复选择”的工程优先级，转向代表关联/候选机制。若成员已经可靠保留但共同精定位在这些成员上系统恶化，并能在固定成员的受控定位对照中改变SR，才提升精定位优先级。当前没有证据优先调RANSAC或扩大硬预算。

## 交付、复现和限制

[REPRODUCE_zh.md](REPRODUCE_zh.md)给出测试、24门禁、952记录、独立日志重算及可视化命令；[REVIEW.md](REVIEW.md)定位代码。配置/数据/权重/父图清单/全部源码SHA在provenance与version；逐对gzip保留G、有效区域、S1–S5、所有原局部比较、正常/辅助点和分数、GT连续残差、几何与ID追踪，纯日志重算不加载网络/图像/特征缓存。结果目录独立、不改历史。

本轮新增：sglm/b_loss_diagnosis.py、sglm/b_loss_offline.py、scripts/diagnose_b_loss.py、scripts/report_b_loss.py、scripts/render_b_loss.py、tests/test_b_loss_diagnosis.py、configs/b_loss_diagnosis_v1.json、两份B_LOSS_DIAGNOSIS文档；其余为新结果文件。

限制：合成名义对齐协议不等于真实物理GT；固定952验证集不是新测试集；辅助依赖GT且是贪心、没有最优性保证；父图上层scene未知；没有生产耗时结论；没有训练或证明语义有效/无效。所有辅助阈值/规则预先固定，没有根据验证结果选最优阈值。本轮诊断完成后停止，不直接实施建议，等待code review与研究决定。

## 代表案例（仅坐标诊断，不导出数据图像）

按预先声明的SR5分组条件取最小index展示，图中GT辅助面板明确标记；连线只是预测target到GT投影的残差，不能当作实际匹配输入。

![A1_success_B_failure_candidate_helped](figures/case_0003.png)

![A1_success_B_failure_member_helped](figures/case_0001.png)

![A1_success_B_failure_neither_single_helped](figures/case_0002.png)

![B_success](figures/case_0008.png)

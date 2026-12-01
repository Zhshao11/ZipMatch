# C/H allocation controls：code review 导航

基座最终交付 `c7e847ff36e861f617c9459bcf790759a6f1cf92`；本轮分支 `codex/cross-domain-allocation-controls-v1`。实际运行版本以 `full952/provenance.json` 为准，最终交付提交由 Git 历史标识，不能将结果提交冒充推理时提交。

## 修改范围

只新增以下文件，旧生产B、权重、模型、训练保护和几何代码均不修改：

- `sglm/cross_domain_allocation.py`：局部表复用、精确C DP、H MIP、选择器契约与状态审计。
- `sglm/cross_domain_allocation_worker.py`：一个样本一个CPU原生求解生命周期，JSON输入/输出，无Torch/CUDA/GT。
- `scripts/cross_domain_allocation_controls.py`：独立实验入口，冻结hash回归、现场B捕获、实际成员坐标、共同后端、推理与GT分界、单独cost24。
- `configs/cross_domain_allocation_controls_v1.json`：完整固定参数及历史版本关系。
- `tests/test_cross_domain_allocation.py`：15项新测试。
- `docs/CROSS_DOMAIN_ALLOCATION_CONTROLS_zh.md`：数学/坐标/并列/失败/复现契约。
- `reports/cross_domain_allocation_controls_v1/`：本轮独立结果、统计器、图、审计与报告。

## 关键审查点

1. `build_tables`：原 `prepare` 先拒绝域间共享端点和重复边；原局部枚举的mask精确定义M_d(k)。中心化只减每个k的常数，以候选数LCM无损计算；所有方法共用同一局部表。ID->实际Coordinates坐标发生在推理捕获侧，不用代表锚点。
2. `allocation_dp`：C/G0主目标分开；共同跨域并列为排序域ID的k向量字典序。此处与历史全局G并列规则不同，历史差异表与现场后端重新计算均必须保留。D0不换局部规则。
3. `_solve_coverage_in_process`：one-hot z、固定总K、双侧16格y精确OR约束、D0真实warm start；G0可行则达到精确上界。原整数目标公因子缩减，目标范围显式检查；锁定原整数目标后逐块base5并列，不加epsilon、不换M_d(k)。
4. `solve_coverage`：子进程生命周期及60秒总时限；非法/异常输出显式记录并保留D0，不伪装最优。返回后在父进程再次精确核验。保留原生崩溃尝试的incident，但不拼接科学结果。
5. `solve_controls`：输入没有GT、细定位、几何结果；输出记录来自原E、原score不变；精确G0>=H>=D0；H双侧覆盖下界；默认生产模块不导入本文件。
6. 实验脚本：先选完B/D0/G0/C/H并执行所有最终几何，再做当前GT审计。历史结果仅供hash和零差异核验，不提供选择依据。所有新方法实际跑共同后端；共有成员边逐值比较。cost24另开推理段，C不算H，H启动/IPC和现场B成本都计入。
7. `summarize.py`：原E/score/hash重新读取，重新求表和对照、核验每条选边/目标/覆盖、共享精定位及原RANSAC，逐对/逐域输出；父图cluster配对bootstrap保持方法配对。

## 已知风险与限制

- H使用SciPy私有绑定，环境固定SciPy1.15.3/HiGHS1.8.0；版本迁移需重新测试。原生崩溃根因未定位，现采用样本子进程隔离；异常、超时不得从主表删除。
- HiGHS optimal 是浮点接口求解器证书，返回整数可行性/原目标另作精确复核，不声称完成独立有理数最优证明。
- H可能主目标最优但并列阶段超时，两种状态分开。原始dual bound、gap、incumbent、是否D0及初解未改善均保存。
- 所有新方法共用M_d(k)，因此H不能为了覆盖在同k里更换域内边。该限制是本受控问题的一部分。
- 4×4粗点格数下界只保护这个具体覆盖指标，不保证正确点覆盖、空间构型或SR提高。
- 952是重复使用的开发诊断材料；父图以上scene相关性未知。单次结果不能证明研究新颖性、泛化或部署收益。
- 不自动训练、不组合C+H、不调阈值/温度、不修改生产B。完成后停止等待审查。

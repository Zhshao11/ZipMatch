# Review导航：成员评分、逐域数量与并列

正式运行提交5c087ee194398eac12906267edd22a44c4585751；起点6a89169f6b2710a15bca858a7e50f030bade1767，分支codex/member-score-diagnosis-v1。生产B和旧G求解代码全部未修改，只有新增诊断文件。

## 审查顺序

1. `sglm/member_score_diagnosis.py`：
   - `prepare`检查唯一边/唯一域来源、原B可行性和同score；跨域共享源/目标立即抛异常。
   - `frontier_for_domain`精确枚举每个基数的主目标、主多解数、原canonical解、最大B重合解。计数与原分数严格分开。
   - `global_frontiers`主目标第一、keep重合第二、稳定成员ID第三；主目标相同解数量cap2。未加epsilon，未使用GT。
   - `diagnose_solutions`生成D/D_keep/G/G_keep，显式检查G=G_keep≥D=D_keep≥B、逐域与全图K、一对一、E包含及原score。
   - `set_transition`严格重构共有/新增/删除，不任意匹配新增删除边。
2. `sglm/member_score_audit.py`：只有这个旁路审计读取GT做粗/细残差、可评价状态与覆盖；候选未选边post=null，不冒充精化GT5。strict rank与stable rank分开，行/列竞争分差保留。
3. `scripts/diagnose_member_scores.py`：版本/hash/缓存协议核对→现场B捕获且检查缓存→无GT精确选解→原后端D/keep→首次GT离线评价。B/G复用已核验缓存；同当前输入下同集合可复用后端并记录backend_source；不同集合不拼接。
4. `tests/test_member_score_diagnosis.py`：14项人工/暴力/并列/共享阻塞/GT隔离/集合重构测试；含Python -O的显式异常不被移除检查。
5. `reports/member_score_diagnosis_v1/summarize.py`：从原E重新求所有精确解、复算rank和集合、所有最终RANSAC；流式导出候选/替换边，逐域/逐对macro与按边micro、父图配对区间。JSON记录tuple转list仅在集合重建中转回tuple，未放宽任何数值容差。
6. `plot.py`、`write_report.py`：仅保存结果可视化与文字。典型退化/改善/并列效果/无明显变化都按预声明最小index规则选，不看画面后挑案例。

## 重要区分

- BF16边同分不等于固定基数匹配目标多解；局部各基数精确多解数、G主多解和keep最大重合均另记。
- G分数总值严格提高不等于每条新增边都严格被偏好。实际新增/删除比较及同域精化标签直接证据单列。
- 全候选的误差只能作粗残差诊断；精化GT5只取该方法实际后端输出。GT_outside_FOV/目标无效区域等单列，GT5_evaluable是nullable，既有残差口径仍保留用于历史可比。
- 逐域D约束是原支持域k_ab，不是原连通分量数量。共享成员时本实现阻塞，不能独立求再去重。
- 原域间独立通过后才把V(k)-V(k-1)用于解释全局名额选择；“分数高的域获得名额”相关性本身不证明校准失效。
- support域数量不是图像覆盖；4×4占用、HHI、熵、正确点凸包分别保留，源/目标分开。
- B→D、D→G的SR差不能相加当归因比例；keep是非GT的同主目标控制，不是新评分算法。
- 当前任务只诊断，不做生产测速。诊断walltime不能和历史normal latency比较。

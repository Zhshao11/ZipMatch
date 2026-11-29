# 交付与同步说明

本轮代码运行于zzvr `/mnt/sda/zhushihao/ZipMatch`，从原仓库622aec2建立独立worktree。验收推理代码为 `9cc070246a24fdfe0acebaf0de57efab7b60dd5e`；结果封存提交另行记录，不改变已测计算路径。

同步目标：[ZipMatch / codex/identity-foundation-v1](https://github.com/Zhshao11/ZipMatch/tree/codex/identity-foundation-v1)。服务器原 `origin` 保持原仓库，新增 `zipmatch` 指向目标。服务器直连GitHub不稳定、原代理不可用，最终同步采用本机既有代理和Keychain凭据，通过SSH获取相同Git对象的临时bare仓库中继推送；不转移凭据至服务器、不关闭TLS校验、不修改全局代理、不强推。

新增或修改的方法文件为：`sglm/identity.py`、`tests/test_identity.py`、`configs/identity_foundation_v1.json`、`scripts/identity_foundation.py`、`scripts/report_identity_foundation.py`、`docs/IDENTITY_FOUNDATION_zh.md`、`README.md`。其余新增均为 `reports/identity_foundation_v1/` 内结果与追溯材料。原骨干、关联、定位、loss、数据加载与几何实现未修改。

最终结果只取 `accepted/`、`summary.json`、`report.md`。`accepted_pre_coordinate_guard/`、`preliminary_*`、根目录的旧check24/validation952等均为本轮预验收记录，保留追溯，不与最终统计合并。最后补充的整数坐标缩放和mask类型检查后，已重做全测试、24对重放、952对原协议验证、train-only梯度检查和三轮配对测速。

最终无GT推理输出另保存在服务器 `runs/identity_foundation_v1/predict_final/prediction.json`；`prediction_verification.json` 证明246个输出点的源代表ID追溯一致，59个内点，与初次示例数值完全相等。未将该原始配对示例混入合成扰动验证。

`execution_manifest.json` 保存实际版本、OMP_NUM_THREADS=4、Torch线程4、OpenCV原生线程192、设备、顺序和私有smoke权重标识。`artifact_manifest.json` 对结果文件逐项计算SHA256。权重和原始图像均留在服务器，未进入本轮Git提交。

完整报告和命令分别见 `report.md` 与 `docs/IDENTITY_FOUNDATION_zh.md`。无当前基座阻塞项；已在验收边界停止，后续模块一等待确认。

# 审计复现

在zzvr仓库根运行，保留原venv，不安装依赖：

```bash
cd /mnt/sda/zhushihao/ZipMatch
export PYTHONPATH=.
export OMP_NUM_THREADS=4
export PY=/mnt/sda/zhushihao/Semantically-Guided-Lightweight-Matching/.venv/bin/python
"$PY" -m pytest -q tests/test_m1_training_readiness.py
"$PY" -m pytest -q
"$PY" scripts/audit_m1_training.py --device cpu --output runs/m1_preflight_replay
```

输出目录必须不存在。审计命令**预期退出码2**，表示训练gate未满足，不是未捕获程序崩溃；gradient_audit.json保存原因。不要用忽略错误码的后台训练器继续执行后续步骤。

本轮没有可批准的完整优化目标，因此没有训练/断点恢复命令、A/B/C成绩或训练曲线。脚本只有前向、autograd.grad依赖查询和保护检查；没有optimizer或参数更新，没有读取几何GT生成压缩或可靠标签。

配置为configs/m1_training_preflight.json，源文件哈希固定到c4dca1c。复现审计不等于训练成功。

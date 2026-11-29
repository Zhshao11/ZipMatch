"""Independently verify and summarize completed identity foundation artifacts."""
import argparse
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--directory',default='reports/identity_foundation_v1');a=ap.parse_args()
    out=Path(a.directory);accepted=out/'accepted'
    def read(path):return json.loads(path.read_text())
    validation=read(accepted/'validation952/evaluation.json');small=read(accepted/'check24/evaluation.json')
    training=read(accepted/'training.json');provenance=validation['provenance'];cfg=provenance['protocol']
    source=Path(cfg['source_root']);rows=validation['pairs']
    assert len(rows)==952 and len({r['pair_id'] for r in rows})==952
    assert len(small['pairs'])==24 and all(r['repeat_equal'] is True for r in small['pairs'])
    assert all(r['repeat_equal'] is None for r in rows)  # full pass compares legacy/history, not a repeat
    assert all(r['bitwise_equal'] and r['historical_exact'] for r in rows)
    assert all(r['bitwise_equal'] and r['historical_exact'] for r in small['pairs'])
    counts={}
    for threshold in [1,3,5]:
        successful=0
        for r in rows:
            ev=r['evaluation'];error=ev['rmse_px']
            expected=bool(ev['solved'] and error is not None and np.isfinite(error) and error<threshold)
            assert expected==ev['success'][str(threshold)]
            successful+=expected
        assert successful/len(rows)==validation['summary'][f'success_rate@{threshold}px']
        counts[f'SR{threshold}_successes']=successful
    solved=[r['evaluation']['rmse_px'] for r in rows if r['evaluation']['solved']]
    assert float(np.median(solved))==validation['summary']['solved_median_rmse_px']
    assert float(np.percentile(solved,90))==validation['summary']['solved_p90_rmse_px']
    history=read(source/cfg['historical_validation'])
    for key in ['image_pairs','solved_pairs','failed_pairs','solved_median_rmse_px','solved_p90_rmse_px','success_rate@3px','success_rate@5px']:
        assert validation['summary'][key]==history['summary'][key]
    assert training['passed'] and training['steps']==2
    assert all(len(r['gradients'])==147 and all(g['norm']>0 and g['nonzero']>0 for g in r['gradients'].values()) for r in training['records'])
    timings={};all_artifacts=[validation,small,training];input_hashes=None
    by_index={r['index']:r for r in rows}
    for method in ['legacy','identity']:
        runs=[];rounds=[]
        for round_number in [1,2,3]:
            artifact=read(accepted/f'timing_{method}_r{round_number}/timing.json')
            all_artifacts.append(artifact);s=artifact['summary']
            assert s['fresh_single_model_process'] and s['exclusive'] and s['runs']==120 and s['pairs']==24
            if input_hashes is None:input_hashes=s['hashes']
            assert input_hashes==s['hashes']
            for r in artifact['records']:
                ev=by_index[r['index']]
                assert r['matches']==ev['matches'] and r['inliers']==ev['estimation']['inliers'] and r['status']==ev['estimation']['status']
                assert np.isfinite(r['latency_ms']) and r['latency_ms']>0
            runs.extend(artifact['records']);rounds.append(dict(round=round_number,median_ms=s['median_ms'],p90_ms=s['p90_ms']))
        timings[method]=dict(measurements=len(runs),pairs=24,rounds=rounds,
            median_ms=float(np.median([r['latency_ms'] for r in runs])),
            p90_ms=float(np.percentile([r['latency_ms'] for r in runs],90)),
            peak_allocated_MiB=max(r['peak_allocated_MiB'] for r in runs),
            peak_reserved_MiB=max(r['peak_reserved_MiB'] for r in runs))
    for artifact in all_artifacts:
        assert artifact['provenance']['git_revision']==provenance['git_revision']
        assert artifact['provenance']['source_sha256']==provenance['source_sha256']
        assert artifact['provenance']['input_artifact_sha256']==provenance['input_artifact_sha256']
    for name,digest in provenance['source_sha256'].items():
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==digest,name
    for name in ['sglm/model.py','sglm/t02/model.py','sglm/t02/loss.py','sglm/t05.py','sglm/evaluation.py','sglm/geometry.py']:
        assert Path(name).read_bytes()==(source/name).read_bytes(),name
    plan=read(source/cfg['training_plan']);train,val=plan['train'],plan['val']
    assert len(train)==7912 and len(val)==952
    for key in ['pair_id','optical_sha256','sar_sha256']:
        assert not ({s[key] for s in train}&{s[key] for s in val}),key
    tests=ET.parse(accepted/'tests.xml').find('testsuite').attrib
    assert tests['failures']=='0' and tests['errors']=='0' and tests['skipped']=='1' and tests['tests']=='187'
    v=validation['summary'];legacy=timings['legacy'];identity=timings['identity']
    summary=dict(passed=True,code_revision=provenance['git_revision'],validation=v,success_counts=counts,timing=timings,
        latency_delta_ms=identity['median_ms']-legacy['median_ms'],tests=dict(passed=186,skipped=1,failures=0),
        training=dict(steps=2,batch=4,gradient_parameter_tensors=147,all_finite_and_nonzero=True,losses=[r['loss'] for r in training['records']]),
        artifact_hashes=provenance['input_artifact_sha256'],source_hashes=provenance['source_sha256'],
        report_script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        caveats=['pooled timing repeats are correlated, not 360 independent image pairs','nominal synthetic GT; residual real misregistration not measured',
            'validation repeatedly used in historical development; no final test used','scene provenance unresolved; no claim of geography-level split independence'])
    with (out/'summary.json').open('x') as f:json.dump(summary,f,indent=2,allow_nan=False)
    report=f'''# ZipMatch identity 基座验收报告

日期：2026-11-29。已完成本轮基座验收，停止于identity模式；模块一、二、三均未实现或接入。

## 代码与复用

- zzvr：`/mnt/sda/zhushihao/ZipMatch`，分支 `codex/identity-foundation-v1`。
- 推理/测试/计时代码提交：`{summary['code_revision']}`。基线来源提交622aec2；交付报告另以提交封存。
- 复用原T05全量B0：37,219参数、全1024查询、原骨干/描述子/互选/局部相关/仿射求解。原实现文件逐字节未改。
- 新增：`sglm/identity.py`、`configs/identity_foundation_v1.json`、`scripts/identity_foundation.py`、`scripts/report_identity_foundation.py`、`tests/test_identity.py`、`docs/IDENTITY_FOUNDATION_zh.md`；README增加当前入口；结果全部另放本目录。未覆盖旧权重、旧结果或划分。
- 缓存引用 -> identity代表/CSR -> 原代表关联 -> 原局部定位 -> 原固定过滤/RANSAC。代表锚点、支持成员、最终点对分开；关联ID可追溯；多成员定位显式报错。

## 正确性与训练检查

- 全仓186通过、1跳过、0失败。跳过的是历史可选教师crop测试，缺transformers；本轮不需要该依赖。
- 新增13个测试实例覆盖identity别名及一一对应、CSR batch边界、坐标往返、裁剪/缩放/padding/非方形、无效mask/空候选/拒配/几何失败、定位追溯、多成员拒绝、固定seed重现、loss及全参数梯度一致性。
- 浮点坐标FP64 atol=1e-12px、rtol=0，整数输入自动转FP32的检查atol=1e-6、rtol=0；新旧预测、训练loss/梯度、仿射矩阵、RMSE和成功标记均要求精确相等（atol=rtol=0）。24对小样本两次运行完全相等；952对新旧预测及历史矩阵/指标全部完全一致。
- 独立从原权重开始的train-only检查：4张train图、batch4、2步，147个参数张量梯度均有限且非零，147个参数张量更新；loss {summary['training']['losses'][0]:.6f} -> {summary['training']['losses'][1]:.6f}。仅证明可训练，不证明收敛或提升。预验收另做两次独立2步，连同最终检查共6次一次性更新；均从原权重独立启动，未用于验证或接力训练。
- 原无GT预测入口实际跑通，示例246对应、59内点；输出在 `runs/identity_foundation_v1/predict_example/prediction.json`，保留代表和关联ID。该示例是原始未扰动配对，不混入952合成评测。
- 验收逐项重算SR/分母/分位数、核对三轮计时输入哈希及匹配/内点/求解状态、核对代码/权重/plan哈希。train7912与val952的pair_id和双侧图像SHA集合无交集。test未读取。

## 原正式协议下的全量基线

| 指标 | 结果 |
| --- | ---: |
| SR@3px | {counts['SR3_successes']}/952 = {100*v['success_rate@3px']:.4f}% |
| SR@5px | {counts['SR5_successes']}/952 = {100*v['success_rate@5px']:.4f}% |
| 几何求解成功 / 失败 / 总数 | {v['fit_successes']} / {v['fit_failures']} / 952 |
| 几何RMSE中位 / P90 | {v['solved_median_rmse_px']:.6f} / {v['solved_p90_rmse_px']:.6f} px |
| 对应数均值 / 中位 | {v['matches_mean']:.4f} / {v['matches_median']:.1f} |
| 源点凸包覆盖中位 | {100*v['median_source_hull_fraction']:.4f}% |
| 源点4×4格占用中位 | {v['median_source_4x4_occupied']:.1f}/16 |

SR严格定义为独立16×16有效探针的逐对RMSE **小于** 3/5px，分母为全部952；求解成功不等于SR成功。误差分位数覆盖全部952个可评价求解样本，包含阈值外样本。源/目标及内点凸包、格占用和PCA诊断逐pair保存于 `accepted/validation952/evaluation.json`，不参与筛选。

小样本24对只作正确性验收，SR@3=8/24、SR@5=12/24，中位5.135343px、P90 11.429822px；不能替代上表正式952结果。

## 统一资源实测

| 方法 | 中位延迟(ms) | P90(ms) | 峰值allocated(MiB) | reserved(MiB) |
| --- | ---: | ---: | ---: | ---: |
| 原B0全量 | {legacy['median_ms']:.4f} | {legacy['p90_ms']:.4f} | {legacy['peak_allocated_MiB']:.4f} | {legacy['peak_reserved_MiB']:.4f} |
| identity基座 | {identity['median_ms']:.4f} | {identity['p90_ms']:.4f} | {identity['peak_allocated_MiB']:.4f} | {identity['peak_reserved_MiB']:.4f} |

设备RTX5090，物理GPU4（UUID `GPU-cb2b0088-8405-6617-efa1-a749f688608a`），Torch2.11.0+cu128，BF16、batch1、Torch线程4。既有24个冻结pair，每对预热3次、每轮5次、三轮；每方法360个相关重复，三轮配对顺序legacy/identity、identity/legacy、legacy/identity，各自新进程单模型。前后CUDA同步，监测同卡无其他CUDA计算进程，不缓存特征、无hooks。

边界CPU uint8图像+mask -> copy/归一化/H2D -> 特征/表示/关联/定位 -> 坐标D2H -> 原有限性/分数过滤及完整仿射RANSAC；包含预处理与传输，排除磁盘读取、模型加载、合成图像生成、GT评价。峰值allocated包含模型/输入/工作区，预热后重置峰值，表内取所有测量最大值；reserved另列。三轮分开统计、每次原始时延、输入哈希与设备信息均在 `accepted/timing_*`。中位/P90对360次重复合并计算，不把它们当360个独立样本；CPU与其他GPU任务共享整机资源。

identity中位延迟相对原B0变化 {summary['latency_delta_ms']:+.4f}ms。该包装层显式构造索引与锚点、检查CSR并保留追溯信息，检查包含CPU/GPU同步；它不减少计算量，不宣称加速。数值输出的零差异与实测接口开销分别报告，不把波动解释为算法收益。

## 复现、状态与限制

完整接口、数据坐标、训练与推理命令见 `docs/IDENTITY_FOUNDATION_zh.md`；独立配置为 `configs/identity_foundation_v1.json`；配置、源文件SHA、权重/plan/subsets标识、seed20261125、版本、精度、命令参数随每个结果保存。依赖未新增，使用原项目专用`.venv`。权重为项目内T03从头训练epoch18/step35604，哈希 `{cfg['checkpoint_sha256']}`；留在原服务器，不下载/发布教师或匹配权重。

完成：审查复用、接口、最小端到端、全测试、无GT推理、train-only梯度检查、小样本重放、952原协议复现、统一资源统计与结果追溯。未做：语义/普通压缩、多成员定位、新补偿/不确定性/几何机制、教师、伪标签、参数搜索、正式新训练或最终test。当前基座无阻塞项。

研究限制：patch GT是合成名义GT；原scene来源未知，scene72点坐标约定未核实；验证集已被历史多轮开发使用。它们不阻塞当前旧协议复现，但阻止据此声称真实场景泛化或未见test成绩。

预验收目录（包括 `accepted_pre_coordinate_guard/` 与 preliminary报告）与最终 `accepted/` 分开保存；最终补充了整数坐标输入的非整数缩放检查及关联mask类型检查；最终统计只取accepted。在正式计时之前，首次UUID检查因PyTorch UUID对象与字符串格式差异退出，未产生计时样本；已修正字符串规范化并在提交版本上完成全部验收。GitHub代理仅在本次git命令以局部选项禁用，未修改共享全局代理或原origin。

本轮验收后停止，等待确认再进入模块一。
'''
    with (out/'report.md').open('x') as f:f.write(report)
    print(json.dumps(dict(passed=True,success_counts=counts,timing=timings),indent=2))


if __name__=='__main__':main()

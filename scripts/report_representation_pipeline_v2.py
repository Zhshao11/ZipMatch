"""Verify v2 artifacts, including frozen files, four-way equality and paired costs."""
import argparse,hashlib,json
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--directory',default='reports/representation_pipeline_v2');a=ap.parse_args()
    out=Path(a.directory)
    read=lambda p:json.loads(p.read_text())
    val=read(out/'validation952/evaluation.json');small=read(out/'check24/evaluation.json');train=read(out/'training/training.json')
    p=val['provenance']['protocol'];rows=val['pairs'];artifacts=[val,small,train]
    assert len(rows)==952 and len({r['pair_id'] for r in rows})==952 and len(small['pairs'])==24
    assert all(r['all_four_predictions_exact'] and r['representative_ids_exact'] for r in rows)
    assert all(r['repeat_exact'] for r in small['pairs'])
    counts={}
    for threshold in [1,3,5]:
        n=0
        for r in rows:
            ev=r['evaluation'];error=ev['rmse_px']
            expected=bool(ev['solved'] and error is not None and np.isfinite(error) and error<threshold)
            assert expected==ev['success'][str(threshold)];n+=expected
        assert n/952==val['summary'][f'success_rate@{threshold}px'];counts[str(threshold)]=n
    assert train['passed'] and train['identity_only'] and not train['compressed_supervision_implemented'] and train['steps']==2
    assert all(r['all_gradients_exact'] and r['all_updated_states_exact'] and len(r['gradients'])==147 for r in train['records'])
    assert all(g['norm']>0 and g['nonzero']>0 for r in train['records'] for g in r['gradients'].values())
    tests=ET.parse(out/'tests.xml').find('testsuite').attrib
    assert tests['failures']=='0' and tests['errors']=='0'
    for f,digest in p['frozen_source_sha256'].items():assert hashlib.sha256(Path(f).read_bytes()).hexdigest()==digest,f
    source_hashes=val['provenance']['source_sha256']
    for f,digest in source_hashes.items():assert hashlib.sha256(Path(f).read_bytes()).hexdigest()==digest,f
    by_index={r['index']:r for r in rows};timing={};input_hashes=None
    for method in ['legacy','frozen','strict','normal']:
        records=[];rounds=[]
        for number in [1,2,3]:
            artifact=read(out/f'timing_{method}_r{number}/timing.json');artifacts.append(artifact)
            s=artifact['summary'];assert s['fresh_single_model_process'] and s['exclusive'] and s['runs']==120
            if input_hashes is None:input_hashes=s['input_hashes']
            assert input_hashes==s['input_hashes']
            for r in artifact['records']:
                reference=by_index[r['index']]
                assert r['matches']==reference['matches'] and r['inliers']==reference['estimation']['inliers'] and r['status']==reference['estimation']['status']
            records.extend(artifact['records']);rounds.append(dict(round=number,median_ms=s['median_ms'],p90_ms=s['p90_ms']))
        timing[method]=dict(measurements=len(records),rounds=rounds,
            median_ms=float(np.median([r['latency_ms'] for r in records])),p90_ms=float(np.percentile([r['latency_ms'] for r in records],90)),
            peak_allocated_MiB=max(r['peak_allocated_MiB'] for r in records),peak_reserved_MiB=max(r['peak_reserved_MiB'] for r in records))
    for artifact in artifacts:
        assert artifact['provenance']['source_sha256']==source_hashes
        assert artifact['provenance']['git_revision']==val['provenance']['git_revision']
        assert artifact['provenance']['input_artifact_sha256']==val['provenance']['input_artifact_sha256']
    summary=dict(passed=True,code_revision=val['provenance']['git_revision'],frozen_reference_revision=p['frozen_reference_revision'],
        tests=dict(total=int(tests['tests']),passed=int(tests['tests'])-int(tests['skipped']),skipped=int(tests['skipped']),failed=0),
        validation=val['summary'],success_counts=counts,timing=timing,
        training=dict(identity_bridge_only=True,compressed_training=False,steps=2,batch=4,gradient_tensors=147,
            all_losses_gradients_updated_states_exact=True,losses=[r['loss'] for r in train['records']]),
        normal_minus_legacy_ms=timing['normal']['median_ms']-timing['legacy']['median_ms'],
        normal_minus_frozen_ms=timing['normal']['median_ms']-timing['frozen']['median_ms'],
        frozen_source_sha256=p['frozen_source_sha256'],source_sha256=source_hashes,
        input_artifact_sha256=val['provenance']['input_artifact_sha256'],
        report_script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    with (out/'summary.json').open('x') as f:json.dump(summary,f,indent=2,allow_nan=False)
    v=summary['validation'];t=summary['tests']
    lines=[
        '# 表示匹配接口修正 v2 验收报告',
        '',
        '日期：2026-11-29。本轮完成进入模块一前的五项接口修正，未实现压缩器、语义模块或多成员定位。',
        '',
        f"代码提交 `{summary['code_revision']}`；冻结v1 `{p['frozen_reference_revision']}`。结果与配置独立存档，原骨干、v1接口、旧loss、数据/权重/阈值/RANSAC均未修改。",
        '',
        '## 修改与契约',
        '',
        '- 新增 `sglm/representation_matching.py`：bmm直接读取两侧representative_features；整数行列ID直接关联，no-match及互选按各侧R；可注入每侧构造器。',
        '- 固定代表预算按侧声明，批内同R，两侧可不同；本轮仍为1024/1024。CSR为batch局部ID，offset末项可不同、未使用成员尾部-1，明确区分代表槽mask和成员长度。',
        '- 静态CSR在构造边界完整验证/认证并缓存，normal检查元数据/版本及设备异步边界断言；strict保留完整扫描；定位不逐样本重复检查整批CSR。',
        '- 新增 `sglm/identity_supervision.py`：只支持原identity布局，细监督经过model.localize与可替换adapter；非identity/多成员拒绝。旧b0_loss仍冻结。',
        '- 新增 `tests/test_representation_matching.py`、`configs/representation_pipeline_v2.json`、运行/汇总脚本、接口说明与代表监督设计稿；README增加v2入口。结果放本目录。',
        '',
        '## 正确性与训练证据',
        '',
        f"全仓 {t['passed']} 项通过，{t['skipped']} 项跳过，0失败；跳过仍为无transformers的历史教师crop测试。新增19项测试实例。",
        '',
        '合成fixture验证：两侧2/3个代表、非格点锚点、动态no-match/互选、固定预算下不同CSR有效长度、非法/修改后索引、空支持域、缓存后无完整CSR扫描/主机tensor布尔读取、代表特征梯度、定位替换梯度和非identity拒绝。修改代表特征会改变关联，修改原缓存不改变关联；完整前向也验证不调用旧correlate/coarse_matches。fixture仅测试接口，未加入生产聚合策略。',
        '',
        '原24对固定小样本四路输出/ID相等且normal重放相等；全952对原B0、冻结v1、新strict、新normal的点/分数/矩阵/指标逐位或精确一致，atol=rtol=0，BN不变。坐标接口仍沿用原测试容差FP64 1e-12、整数转FP32 1e-6（均rtol0）。',
        '',
        f"identity训练桥在bootstrap/预测窗的loss与梯度单测通过；真实train固定4图batch4的2步BF16对照中，147个参数张量梯度均有限非零，loss/全部梯度/更新后完整state_dict与冻结v1+旧loss完全一致。loss {summary['training']['losses'][0]:.6f} -> {summary['training']['losses'][1]:.6f}。可学习定位adapter仅在测试fixture中出现，已验证能收到梯度；生产仍为原局部头。",
        '',
        '预检查首次发现共享正反向温度表达式改变BF16训练时的反向累加舍入，已恢复原独立表达式并通过零容差重验。失败预检查目录留在runs，不计入最终结果；未用重新训练或放宽容差掩盖差异。正式检查之外另有一次独立成功的2步预检查，两个都从冻结权重重新开始，未接力训练，所有验证使用原权重。',
        '',
        '**上述训练证据只证明identity新接口可训练，不能证明压缩代表监督正确或未来多成员定位可训练。** 压缩监督只有设计稿：按原成员集合经GT几何映射分配到目标支持域，保留一对多质量/已知不可关联no-match/未知ignore；不以锚点投影当唯一GT。训练前仍需实现并验收该规则与明确的多成员定位，当前没有压缩训练。',
        '',
        '## 原协议952对结果',
        '',
        '| 指标 | 结果 |','| --- | ---: |',
        f"| SR@3px | {counts['3']}/952 = {100*v['success_rate@3px']:.4f}% |",
        f"| SR@5px | {counts['5']}/952 = {100*v['success_rate@5px']:.4f}% |",
        f"| 求解成功/失败/总数 | {v['fit_successes']}/{v['fit_failures']}/952 |",
        f"| 几何RMSE中位/P90 | {v['solved_median_rmse_px']:.6f}/{v['solved_p90_rmse_px']:.6f}px |",
        f"| 对应数均值/中位 | {v['matches_mean']:.4f}/{v['matches_median']:.1f} |",
        '',
        'SR为独立16×16有效探针逐对RMSE严格小于阈值，分母全部952，包括求解失败；误差分位数覆盖所有可评价求解样本，包含阈值外样本。每对源/目标及内点空间分布诊断保留于validation952/evaluation.json。数据是原配对假设上的合成扰动名义GT；scene来源未知、val历史开发多次使用，未读取最终test。',
        '',
        '## 同轮统一资源实测',
        '',
        '| 方法 | 中位ms | P90ms | allocated MiB | reserved MiB |','| --- | ---: | ---: | ---: | ---: |',
    ]
    names={'legacy':'原B0','frozen':'冻结v1','strict':'v2 strict','normal':'v2 normal'}
    for method,data in timing.items():
        lines.append(f"| {names[method]} | {data['median_ms']:.4f} | {data['p90_ms']:.4f} | {data['peak_allocated_MiB']:.4f} | {data['peak_reserved_MiB']:.4f} |")
    lines.extend([
        '',
        f"normal相对原B0 {summary['normal_minus_legacy_ms']:+.4f}ms，相对冻结v1 {summary['normal_minus_frozen_ms']:+.4f}ms。没有运行压缩模型，不能把接口开销变化称为语义压缩加速。strict/normal使用同一v2计算和原始完整代表预算，并单列冻结v1及原B0供比较。",
        '',
        'RTX5090物理卡4，UUID GPU-cb2b0088-8405-6617-efa1-a749f688608a；BF16、batch1、Torch线程4、OpenCV原生线程192、OMP_NUM_THREADS=4。原24个冻结pair，每对预热3、每轮5次、三轮，每方法360个相关重复，各方法/轮新进程单模型，同卡独占、无hook、不缓存图像/描述子。轮顺序见配置；全部计时匹配/内点/状态与完整评价逐对相等，CPU输入哈希四路完全一致。',
        '',
        'CPU uint8图像+mask到仿射完成，包含copy/归一化/H2D/特征/表示/关联/定位/D2H/原过滤/RANSAC；排除磁盘读取、模型加载、合成图像生成和GT指标。CUDA前后同步；预热后重置峰值，allocated包含常驻模型/输入/静态索引/工作区，不扣workspace，reserved另列；首次静态CSR认证落在既有预热阶段，后续版本/边界检查计入测量。中位/P90合并360个相关重复计算，不视为360个独立图像。CPU及其他GPU共享整机资源，不作跨设备速度保证。',
        '',
        '## 复现与状态',
        '',
        '接口/数据契约、严格与正常模式及运行命令见docs/REPRESENTATION_PIPELINE_V2_zh.md；代表监督设计约束见docs/REPRESENTATIVE_SUPERVISION_DESIGN_zh.md。源码/输入哈希、git版本、seed20261125、精度、设备与命令随结果保存；无需新依赖、外部下载或权重。',
        '',
        '本轮五项修正完成，仍停止于模块一之前。当前identity链路无阻塞；压缩训练明确尚未实现，未来必须先冻结代表监督规则并解决支持域定位，不能使用旧训练检查作为压缩验收。没有改动历史权重/结果/划分，没有长训练、教师或超参搜索。',
    ])
    with (out/'report.md').open('x') as f:f.write('\n'.join(lines)+'\n')
    print(json.dumps(dict(passed=True,tests=summary['tests'],timing=timing),indent=2))


if __name__=='__main__':main()

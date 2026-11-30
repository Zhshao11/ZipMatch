"""Independent checks and review report for bounded module-one artifacts."""
import argparse,hashlib,json,subprocess
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--directory',default='reports/semantic_compression_m1');a=ap.parse_args()
    out=Path(a.directory);read=lambda p:json.loads(p.read_text())
    config=read(Path('configs/semantic_compression_m1_smoke.json'))
    assert config['formal_semantic_mode'] is None and not config['module_enabled_by_default']
    for file,digest in config['frozen_sources'].items():
        assert hashlib.sha256(Path(file).read_bytes()).hexdigest()==digest,file
        assert Path(file).read_bytes()==subprocess.check_output(['git','show',config['expected_base_revision']+':'+file]),file
    tests=ET.parse(out/'tests.xml').find('testsuite').attrib
    assert tests['failures']=='0' and tests['errors']=='0'
    regression=read(out/'v2_check24/evaluation.json')
    assert len(regression['pairs'])==24 and regression['summary']['all_four_predictions_exact'] and regression['summary']['all_historical_exact']
    assert all(row['repeat_exact'] and row['representative_ids_exact'] for row in regression['pairs'])
    training=read(out/'semantic_smoke/training.json');assert training['passed'] and training['synthetic_only']
    assert training['steps']==3 and training['checkpoint_reload_exact'] and training['empty_reliability_count']==0
    assert training['unique_prototype_state_keys']==['prototype_bank.prototypes']
    for row in training['records']:
        for part in ['heads.optical','heads.sar','prototype_bank']:
            values=[g['norm'] for name,g in row['gradients'].items() if name.startswith(part)]
            assert values and np.isfinite(values).all() and sum(values)>0
        assert row['components']['reliable_pair_js']['effective_count']==24
    hashes=training['provenance']['source_sha256'];revision=training['provenance']['code_revision']
    costs={};artifacts=[training]
    for source in ['precomputed','online']:
        for path in ['identity','uniform','structure','semantic']:
            artifact=read(out/f'{source}_{path}/diagnostic.json');artifacts.append(artifact);s=artifact['summary']
            assert len(artifact['records'])==6 and len(artifact['examples'])==2
            expected=[1,1024,1024] if path=='identity' else [1,256,128]
            assert all(r['correlation_shape']==expected and r['latency_ms']>0 for r in artifact['records'])
            assert s['semantic_modules_executed']==(path=='semantic' and source=='online')
            assert s['semantic_parameter_counts']['total']==(training['parameter_counts']['total'] if path=='semantic' and source=='online' else 0)
            if path=='semantic':
                for example in artifact['examples']:
                    assert all(d['lambda_zero_equals_structure'] for d in example['semantic_diagnostics'])
                    for diag in example['semantic_diagnostics']:
                        compression=diag['original_compression']
                        assert all(image['valid_positions']==1024 for image in compression['per_image'])
                        assert compression['semantic_quality_weighting'] is False
            assert s['median_ms']==float(np.median([r['latency_ms'] for r in artifact['records']]))
            assert s['p90_ms']==float(np.percentile([r['latency_ms'] for r in artifact['records']],90))
            costs[source+'_'+path]=s
    for artifact in artifacts:
        prov=artifact['provenance'];assert prov['code_revision']==revision and prov['source_sha256']==hashes
        assert not prov['semantic_quality_claim'] and not prov['registration_SR_reported'] and not prov['compressed_matching_training']
    for path in ['identity','uniform','structure']:
        cached=read(out/f'precomputed_{path}/diagnostic.json');online=read(out/f'online_{path}/diagnostic.json')
        assert [e['support_sha256'] for e in cached['examples']]==[e['support_sha256'] for e in online['examples']]
    for file,digest in hashes.items():assert hashlib.sha256(Path(file).read_bytes()).hexdigest()==digest,file
    summary=dict(passed=True,date='2026-11-30',code_revision=revision,base_revision=config['expected_base_revision'],
        tests=dict(total=int(tests['tests']),passed=int(tests['tests'])-int(tests['skipped']),skipped=int(tests['skipped']),failed=0),
        regression=dict(frozen_v2_pairs=24,predictions_ids_matrices_metrics_exact=True,tolerance=0),
        parameter_counts=training['parameter_counts'],synthetic_gradient_steps=3,
        synthetic_losses=[r['total_loss'] for r in training['records']],costs=costs,formal_semantic_mode=None,
        no_new_compressed_SR=True,no_multimember_localization=True,no_compressed_matching_training=True,
        source_sha256=hashes,frozen_source_sha256=config['frozen_sources'],
        report_script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    with (out/'summary.json').open('x') as f:json.dump(summary,f,indent=2,allow_nan=False)
    count=summary['parameter_counts'];t=summary['tests']
    lines=[
        '# 模块一实现与验收报告', '',
        '日期：2026-11-30。已实现可替换双分支语义提取、独立语义loss、固定预算语义引导局部集合压缩及v2代表关联接入。模块默认关闭，未决定正式语义路线。', '',
        f"基座 `{summary['base_revision']}`，开始时工作区干净；运行代码 `{revision}`，分支 `codex/semantic-compression-m1`，zzvr `/mnt/sda/zhushihao/ZipMatch`。原v1/v2、权重、划分、旧结果/训练禁令均保留，冻结文件逐字节对照通过。", '',
        '## 实现与接口', '',
        '新增sglm/m1的grid、semantic、losses、compression、pipeline、diagnostics模块及__init__；新增测试、独立smoke配置、运行/汇总脚本与docs/SEMANTIC_COMPRESSION_M1_zh.md；README增加opt-in入口。模块一不改旧代码计算。', '',
        'valid_mask、semantic_available和训练pair_supervision_mask分离；显式nodata/原图范围同步crop/resize/pad，不按SAR暗度或GT推断。网格coverage用精确像素面积交叠，部分覆盖/非整除尺寸明确；256→32与旧mask规则一致。', '',
        '光学/SAR私有Conv-GN-GELU双头共享唯一prototype bank，单图接口不接收对方特征或GT；原匹配器冻结/eval。语义输出含概率/嵌入/valid/available/熵代理/可选quality、完整grid与语义空间；四邻接JS边界可派生。预计算provider核验空间、版本、类别、checkpoint和坐标，合成provider仅供测试。显式类别/latent模式均可显式构造，但正式模式仍null。', '',
        '统一v2 Representation/SupportLayout；固定每侧有效预算，CSR允许各batch项有效成员长度不同并以-1填尾。每个有效成员覆盖一次，组四连通且不跨cell/无效区；预算下界按单元内连通分量求和。参考配置32×32粗格、8×8 cell（4×4单元）、两侧预算256/128。', '',
        '结构代价用原描述子的独立归一化度量副本，Delta/(4*实际cell容量)；语义代价为接触边JS/log2均值，总代价C_feat+lambda*C_sem。CPU全图堆贪心、最小成员ID确定性tie-break，更新组均值/大小/邻接/接触边。语义软惩罚允许预算迫使跨界，候选/接受代价和高JS合并逐步留档。', '',
        'uniform/structure/semantic均用原始描述子均值后归一化；近零均值用最小合法成员回退，全近零输出零并计数。锚点只是成员坐标均值。identity不运行语义；uniform不支持的mask/预算报错；structure与semantic同实现，lambda=0完全一致。缺语义不回退。', '',
        '压缩结果直接调用原v2 M_o×M_s代表关联，无隐藏N_o×N_s相关；保留原单候选与互选（可能限制支持域召回）。非identity定位与匹配训练继续拒绝，不拟合锚点、不实现模块二/三。', '',
        '## 测试与合成梯度', '',
        f"全仓 {t['passed']} 通过、{t['skipped']} 跳过、0失败；跳过为历史可选教师crop缺transformers。本轮新增36个测试实例。原v2 24对四路预测/ID/几何矩阵/指标及normal重放完全一致，沿用容差0；旧952对历史结果未改写，本轮未做全量新精度实验。", '',
        '测试内容包含：有效区域传播/非整除coverage；两头独立/单bank/单图独立性/模式元数据/概率与温度/错位/checkpoint/空监督；所有损失梯度；分组覆盖/四连通/边界/预算/碎片/批内CSR长度/tie/近零回退；逐步合并与独立穷举代价对照；不同语义边界改变分组、同质与lambda0对照、强制跨界和空间打乱；实际缩小的bmm/不同两侧预算/定位与训练保护。', '',
        '概率合法性atol1e-5/rtol0；覆盖率手工例atol1e-7/rtol0；合并代价独立穷举atol1e-12/rtol0；聚合独立期望atol1e-7/rtol0；分组/成员映射/路径对照/checkpoint和旧回归均精确比较。继承坐标测试FP64 atol1e-12、整数转FP32 atol1e-6，均rtol0。', '',
        f"实际参数：optical={count['optical']}、SAR={count['sar']}、单一共享prototype bank={count['shared_prototype_bank']}、总计={count['total']}；架构规格：{json.dumps(config['semantic_smoke'],ensure_ascii=False)}。", '',
        f"GPU只做3步合成语义loss优化，batch2、4×6特征格、FP32，双侧48×2个合成类监督位置、24个显式可靠配对/负样本anchor。每步光学头、SAR头、共享原型梯度均有限非零；独立checkpoint加载逐位重放通过，空可靠监督count0且可反传零值。总loss序列为{summary['synthetic_losses']}。", '',
        '这不是匹配训练：使用独立语义loss，合成类别/对应/负样本显式声明，不通过identity匹配桥；没有OS人工语义标签或可靠预训练权重。最终3步之外，CPU预检和GPU预验收各独立做过3步，均从随机初始化开始，未接力训练。loss下降、主题占用均匀或随机分组变化不能当真实语义证据。', '',
        '## 小样本实现开销', '',
        '| 语义来源/边界 | 路径 | 中位ms | P90ms | 峰值allocated MiB | 实际相关矩阵 |',
        '| --- | --- | ---: | ---: | ---: | --- |',
    ]
    for source in ['precomputed','online']:
        for path in ['identity','uniform','structure','semantic']:
            s=costs[source+'_'+path];shape='1024×1024' if path=='identity' else '256×128'
            lines.append(f"| {source} | {path} | {s['median_ms']:.4f} | {s['p90_ms']:.4f} | {s['peak_allocated_MiB']:.4f} | {shape} |")
    lines.extend(['','另一次带同步的semantic路径阶段剖析如下（对两幅图像对分别计算两侧合计后取中位；仅诊断，不相加作为上述总时延）：','',
        '| 来源 | 语义提取/lookup ms | CPU分组 ms | CSR ms | 聚合 ms | 相关 ms | 解码 ms |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |'])
    for source in ['precomputed','online']:
        artifact=read(out/f'{source}_semantic/diagnostic.json');profiles=[e['profile'] for e in artifact['examples']]
        sem=float(np.median([p['optical_semantic_ms']+p['sar_semantic_ms'] for p in profiles]))
        substages={key:float(np.median([sum(p[side+'_compressor_substages'][key] for side in ['optical','sar']) for p in profiles])) for key in ['grouping_cpu','csr_construction','aggregation']}
        corr=float(np.median([p['correlate_ms'] for p in profiles]));decode=float(np.median([p['decode_ms'] for p in profiles]))
        lines.append(f"| {source} | {sem:.4f} | {substages['grouping_cpu']:.4f} | {substages['csr_construction']:.4f} | {substages['aggregation']:.4f} | {corr:.4f} | {decode:.4f} |")
    lines.extend([
        '',
        'precomputed：缓存原匹配特征+按需预计算合成概率 -> 压缩/关联/解码，排除骨干/语义提取；online：CPU原uint8 -> 归一化/H2D/冻结骨干 -> 仅semantic路径运行随机双头 -> 压缩/关联/解码。identity/uniform/structure未偷偷运行语义。每路径/来源各新进程，原训练清单前2对，原始无扰动SAR、真实范围默认valid，记录文件SHA，不用GT生成mask。', '',
        '设备RTX5090物理卡4、UUID GPU-cb2b0088-8405-6617-efa1-a749f688608a，Torch2.11.0+cu128；FP32、batch1、Torch线程4，每图warmup1/repeat3，共6个相关重复。开始/每对检查独占，CUDA前后同步。峰值包含常驻冻结模型、缓存原特征/输入/可选语义及工作区，预热后reset；reserved每条原始记录另存。CPU与其他GPU共享整机，无新锁频或外部进程干预。', '',
        '分组为CPU float64 Python heap，包含GPU→CPU同步；成员聚合在原设备执行。另一次同步profile记录语义提取/lookup、分组、CSR、聚合、关联/解码各段，位于每份diagnostic.json的examples.profile，不能把阶段中位数相加充当总时延。端到端计时保留已有compressor内部同步；不同边界时延不与v2完整配准混用。', '',
        '在线随机语义与合成预计算语义是实现成本的两种来源，不能比较成语义质量优劣。高JS边合并、代价分布、熵/主题占用/embedding variance、空间打乱与lambda0均逐样本留档。没有局部定位/几何求解，因此本表不是配准端到端延迟，也不证明配准更快；参考CPU堆可能明显慢于原完整关联。', '',
        '## 已完成、限制与未决研究', '',
        '实现完成/测试通过：有效区域、双分支可替换语义/单bank、统一输出、独立loss、四条压缩路径、预算/CSR/回退、v2关联、诊断、旧回归。真实语义可靠、压缩策略更优、最终配准更准、端到端配准更快：均未证明，也未声称。', '',
        '限制：分组不可微且CPU循环/传输开销显式存在；动态语义对象每次严格内容检查；uniform只支持全有效块布局；semantic需要每个有效成员available；共享原型只提供共同参数空间，不能单独保证跨模态语义对齐；外部quality加权首版未实现且启用即报错；单候选互选可能限制支持域召回；多成员定位/压缩匹配训练缺失但保护保留。', '',
        '未决：显式类别还是潜在主题；标签来源/类别体系；实际预训练/数据需求；跨模态可靠区域的来源；正式防塌缩目标与权重；目标域语义质量/边界审计；正式训练预算与共同多成员定位后端。', '',
        '完整设计/接口/命令见docs/SEMANTIC_COMPRESSION_M1_zh.md；配置与每结果中的provenance固定基座、权重/清单/源码哈希、随机种子、设备、精度和运行参数。没有下载大模型、新数据、长训练、超参搜索或新正式测试。完成本轮后停止，待后续研究决策。',
    ])
    with (out/'report.md').open('x') as f:f.write('\n'.join(lines)+'\n')
    print(json.dumps(dict(passed=True,tests=summary['tests'],parameters=count,costs={k:v['median_ms'] for k,v in costs.items()}),indent=2))


if __name__=='__main__':main()

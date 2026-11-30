"""Verify the three M1 contract corrections without mixing old 8x8 results."""
import argparse,hashlib,json,subprocess
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--directory',default='reports/m1_contract_fixes');a=ap.parse_args()
    out=Path(a.directory);read=lambda p:json.loads(Path(p).read_text())
    cfg=read('configs/m1_contract_fixes_smoke.json');assert cfg['compression']['cell_hw']==[4,4]
    assert cfg['formal_semantic_mode'] is None
    tests=ET.parse(out/'tests.xml').find('testsuite').attrib
    assert tests['errors']=='0' and tests['failures']=='0'
    regression=read(out/'v2_check24/evaluation.json')
    assert len(regression['pairs'])==24 and regression['summary']['all_four_predictions_exact'] and regression['summary']['all_historical_exact']
    train=read(out/'semantic_smoke/training.json');assert train['passed'] and train['steps']==3 and train['synthetic_only']
    assert train['unique_prototype_state_keys']==['prototype_bank.prototypes']
    for row in train['records']:
        assert row['components']['reliable_pair_js']['statistics']['distribution']=='pre_prototype_dropout'
        for prefix in ['heads.optical','heads.sar','prototype_bank']:
            assert sum(g['norm'] for name,g in row['gradients'].items() if name.startswith(prefix))>0
    artifacts=[train];costs={};support_hashes={}
    for source in ['precomputed','online']:
        for path in ['identity','uniform','structure','semantic']:
            artifact=read(out/f'{source}_{path}/diagnostic.json');artifacts.append(artifact)
            s=artifact['summary'];assert len(artifact['records'])==6
            assert s['semantic_modules_executed']==(source=='online' and path=='semantic')
            assert all(r['correlation_shape']==([1,1024,1024] if path=='identity' else [1,256,128]) for r in artifact['records'])
            assert s['median_ms']==float(np.median([r['latency_ms'] for r in artifact['records']]))
            for example in artifact['examples']:
                assert len(example['image_bindings'])==2
                for side,binding in enumerate(example['image_bindings']):
                    assert binding['sample_ids']==[example['pair_id']] and binding['modality']==['optical','sar'][side]
                    assert binding['preprocessing_id'] and len(binding['input_sha256'][0])==64
                if path!='identity':assert all(r['maximum']<=16 for r in example['group_size_ranges'])
                if path=='semantic':
                    assert all(d['lambda_zero_equals_structure'] for d in example['semantic_diagnostics'])
                    for diag in example['semantic_diagnostics']:
                        assert diag['original_compression']['config']['cell_hw']==[4,4]
                        assert all(r['component_lower_bound']==64 for r in diag['original_compression']['per_image'])
            support_hashes[source+'_'+path]=[e['support_sha256'] for e in artifact['examples']]
            costs[source+'_'+path]=s
    for path in ['identity','uniform','structure']:
        assert support_hashes['precomputed_'+path]==support_hashes['online_'+path]
    hashes=train['provenance']['source_sha256'];revision=train['provenance']['code_revision']
    for artifact in artifacts:
        assert artifact['provenance']['source_sha256']==hashes and artifact['provenance']['code_revision']==revision
    for file,digest in hashes.items():assert hashlib.sha256(Path(file).read_bytes()).hexdigest()==digest,file
    for file,digest in cfg['frozen_sources'].items():assert hashlib.sha256(Path(file).read_bytes()).hexdigest()==digest,file
    # Keep old 8x8 config/results intact and verifiable against the prior delivery.
    for file in ['configs/semantic_compression_m1_smoke.json','reports/semantic_compression_m1/report.md','reports/semantic_compression_m1/summary.json']:
        assert Path(file).read_bytes()==subprocess.check_output(['git','show',cfg['expected_m1_base_revision']+':'+file]),file
    summary=dict(passed=True,code_revision=revision,prior_delivery=cfg['expected_m1_base_revision'],
        tests=dict(passed=int(tests['tests'])-int(tests['skipped']),skipped=int(tests['skipped']),failed=0),
        cell_hw=[4,4],cells_on_32_grid=64,max_members_per_group=16,unchanged_reference_pairs=24,zero_tolerance=True,
        dropout_consistency='differentiable_pre_dropout_distribution; independent single-image masks excluded from paired_JS',
        cache_binding=['ordered_sample_ids','modality','preprocessing_id','optional_actual_input_tensor_sha256'],
        synthetic_steps=3,synthetic_losses=[r['total_loss'] for r in train['records']],costs=costs,
        source_sha256=hashes,report_script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        formal_semantic_mode=None,compressed_SR=False,multimember_localization=False)
    with (out/'summary.json').open('x') as f:json.dump(summary,f,indent=2,allow_nan=False)
    lines=['# 模块一三项契约修正验收','',f"代码提交 `{revision}`；原交付 `{cfg['expected_m1_base_revision']}`。开发分支 `codex/m1-contract-fixes`，历史8×8配置和结果原样保留，新结果独立放本目录。",'',
        '## 修正内容','',
        '1. 默认cell_hw恢复(4,4)，32×32粗网格分成64个单元，每组最多16位置；预算下界为单元内连通分量数之和。结构项仍为Delta/(4*实际单元容量)，完整4×4单元分母64；旧8×8分母256，两者不等价，同lambda不能当等效设置。新配置configs/m1_contract_fixes_smoke.json；旧配置仅作为8×8历史保留。',
        '2. 单图provider保留dropout分布，同时输出可微的consistency_probabilities（softmax在dropout之前）。paired_js只读未屏蔽分布。单图接口无对方图像/随机状态同步；两侧允许独立keep，不能把随机屏蔽当跨模态差异。带dropout标记却没有clean分布时明确拒绝。',
        '3. 新增ImageBinding：有序样本ID、模态、预处理配方/版本、可选实际预处理输入张量SHA256。缓存生成端保存binding，读取端显式提供期望binding，连同原空间/grid/mask核对；包装器禁止双侧隐式复用单图预计算provider。启用哈希时包装器核验本次真实输入；无哈希时只做元数据身份检查，仍依赖调用者真实ID。旧无身份缓存必须重导出，不会静默兼容。','',
        '## 测试与回归','',
        f"全仓 {summary['tests']['passed']} 通过、{summary['tests']['skipped']} 历史可选教师测试跳过、0失败；新增11个测试实例。原v2 24对四路点/分数/代表ID/矩阵/指标及重放继续精确一致，容差0。",'',
        '针对性检查：32×32默认64组每组16成员；4×4/8×8实际容量归一化独立重算；同嵌入、互斥dropout掩码产生原始JS=log2但paired_JS=0；不同嵌入时clean_JS有梯度到两头和单bank；同网格同mask的错样本/模态/配方/hash/批序/缺身份缓存拒绝；正确双侧缓存完整接入成功，真实图像内容变更拒绝。','',
        '比较沿用明确容差：身份/索引/组大小/缓存/旧回归/clean分布及paired_JS结果精确比较；独立代价FP64 atol1e-12、互斥分布JS期望atol1e-7，均rtol0。既有概率归一化容差1e-5不变。','',
        f"独立合成监督仅3步，loss为{summary['synthetic_losses']}；共享原型仍单一注册，真实语义模式未选择。未启动正式训练，不报告语义提升或新压缩SR。",'',
        '## 4×4配置的小样本实现开销','',
        '| 来源/边界 | 路径 | 中位ms | P90ms | allocated MiB |','| --- | --- | ---: | ---: | ---: |']
    for source in ['precomputed','online']:
        for path in ['identity','uniform','structure','semantic']:
            c=costs[source+'_'+path];lines.append(f"| {source} | {path} | {c['median_ms']:.4f} | {c['p90_ms']:.4f} | {c['peak_allocated_MiB']:.4f} |")
    lines+=['',
        'RTX5090 GPU4、FP32、batch1、Torch线程4；原训练清单前2对未扰动图像，每图预热1/重复3，每路径来源独立进程；CPU共享、GPU独占检查、前后CUDA同步。cached边界为缓存原特征/合成概率至压缩关联；online为CPU uint8至H2D/骨干/按需随机语义/压缩关联。当前在线semantic包含实际输入内容哈希核验及其GPU→CPU开销，缓存侧包含绑定匹配检查；峰值含常驻模型/缓存/工作区，reserved逐条另存。',
        '四条路径当前都标明4×4配置。不能将本表和历史8×8表当等价设置比较加速或语义效果；这里仍是CPU堆参考实现、不同边界的小样本开销，未做精定位或几何求解，不是配准端到端耗时。分组/CSR/聚合/语义等分段profile仍保存在diagnostic.json中，不相加替代总时间。','',
        '## 运行与限制','',
        '在zzvr /mnt/sda/zhushihao/ZipMatch，PYTHONPATH=.、OMP_NUM_THREADS=4，使用原venv。命令：python -m pytest -q；python scripts/representation_pipeline_v2.py check --output <新目录>；python scripts/semantic_compression_m1.py semantic-smoke --gpu-uuid <UUID> --output <新目录>；benchmark --path identity|uniform|structure|semantic --source precomputed|online --gpu-uuid <UUID> --output <新目录>。CUDA_VISIBLE_DEVICES必须与UUID相同，默认新4×4配置；输出存在则拒绝覆盖。',
        '完整ImageBinding与clean_JS契约见docs/SEMANTIC_COMPRESSION_M1_zh.md。当前模块默认仍关闭，多成员定位/压缩匹配训练保护不变；正式显式类别/潜在主题、可靠监督区域和共同定位后端仍待研究决策。本轮完成后停止。']
    with (out/'report.md').open('x') as f:f.write('\n'.join(lines)+'\n')
    print(json.dumps(dict(passed=True,tests=summary['tests'],cell_hw=summary['cell_hw'],costs={k:v['median_ms'] for k,v in costs.items()}),indent=2))


if __name__=='__main__':main()

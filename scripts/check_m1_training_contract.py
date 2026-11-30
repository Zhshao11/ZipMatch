"""Readiness/role checks and exact frozen hard-path regression. NO optimization."""
import argparse,hashlib,importlib.util,io,json,subprocess,sys,tarfile,tempfile
from pathlib import Path
import torch
from sglm.m1.training_contract import validate_contract,require_training_ready
from sglm.m1.pipeline import ModuleOneMatcher,ModuleOneConfig
from sglm.m1.compression import CompressionConfig
from sglm.m1.semantic import DualBranchProvider,SemanticSpace
from sglm.t02.data import load_t02_config


def write(path,value):
    with Path(path).open('x') as f:json.dump(value,f,indent=2,allow_nan=False)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--config',default='configs/m1_training_contract.json');ap.add_argument('--output',required=True)
    a=ap.parse_args();out=Path(a.output);out.mkdir(parents=True,exist_ok=False);torch.set_num_threads(4)
    cfg=json.loads(Path(a.config).read_text());status=validate_contract(cfg)
    try:require_training_ready(cfg)
    except ValueError as error:training_guard=dict(rejected=True,message=str(error))
    else:raise AssertionError('Default unresolved contract unexpectedly permits training')
    choices={}
    for p in sorted(Path('configs/m1_training_contract_examples').glob('*.json')):
        option=json.loads(p.read_text());choices[p.name]=validate_contract(option)
        try:require_training_ready(option)
        except ValueError:pass
        else:raise AssertionError('Review-only example permits training')
    base=cfg['base_revision'];frozen_files=['sglm/m1/compression.py','sglm/m1/pipeline.py','sglm/m1/semantic.py',
        'sglm/representation_matching.py','sglm/identity_supervision.py','sglm/model.py','sglm/t02/model.py','sglm/t02/loss.py']
    freeze={}
    for file in frozen_files:
        data=Path(file).read_bytes();assert data==subprocess.check_output(['git','show',base+':'+file]),file
        freeze[file]=hashlib.sha256(data).hexdigest()
    # Frozen package imports under an independent name; no baseline file overwritten.
    archive=subprocess.check_output(['git','archive',base,'sglm'])
    with tempfile.TemporaryDirectory(prefix='zipmatch-m1-contract-regression-') as temp:
        with tarfile.open(fileobj=io.BytesIO(archive)) as tar:tar.extractall(temp)
        root=Path(temp)/'sglm';spec=importlib.util.spec_from_file_location('frozen_m1_contract',root/'__init__.py',submodule_search_locations=[str(root)])
        package=importlib.util.module_from_spec(spec);sys.modules[spec.name]=package;spec.loader.exec_module(package)
        from frozen_m1_contract.m1.pipeline import ModuleOneMatcher as OldMatcher,ModuleOneConfig as OldConfig
        from frozen_m1_contract.m1.compression import CompressionConfig as OldCompression
        from frozen_m1_contract.m1.semantic import DualBranchProvider as OldProvider,SemanticSpace as OldSpace
        torch.manual_seed(20261130);optical=torch.rand(1,3,256,256);sar=torch.rand(1,1,256,256)
        mask=torch.ones(1,256,256,dtype=torch.bool);matching=load_t02_config();records=[]
        with torch.inference_mode():
            for mode in ['identity','uniform','structure','semantic']:
                budget=(1024,1024) if mode=='identity' else (256,128)
                def create(mc,cc,bc,pc,sc):
                    torch.manual_seed(17)
                    provider=pc(sc('synthetic_test',4,'frozen-regression-fixture','1','random_untrained'),
                        in_channels=64,hidden=8,embedding_dim=4,groups=2) if mode=='semantic' else None
                    configs=[bc(mode,budget[0]),bc(mode,budget[1],uniform_block_hw=(2,4))]
                    return mc(matching,cc(True,*configs),provider).eval()
                old=create(OldMatcher,OldConfig,OldCompression,OldProvider,OldSpace)
                new=create(ModuleOneMatcher,ModuleOneConfig,CompressionConfig,DualBranchProvider,SemanticSpace)
                old_out=old(optical,sar,mask,mask);new_out=new(optical,sar,mask,mask)
                for key in ['coarse_correlation','row_logits','reverse_logits']:
                    assert torch.equal(old_out[key],new_out[key]),(mode,key)
                for op,np in zip(old_out['representations'],new_out['representations']):
                    for name in ['representative_features','representative_anchors','representative_valid_mask','support_indices','support_offsets']:
                        assert torch.equal(getattr(op,name),getattr(np,name)),(mode,name)
                oa=old.associate(old_out,0);na=new.associate(new_out,0)
                for name in ['source_ids','target_ids','scores','valid_mask','association_ids']:
                    assert torch.equal(getattr(oa,name),getattr(na,name)),(mode,name)
                if mode=='identity':
                    om=old.localize(old_out,oa);nm=new.localize(new_out,na)
                    assert torch.equal(om.source_points,nm.source_points) and torch.equal(om.target_points,nm.target_points)
                    localize='identity_public_localize_exact'
                else:
                    for m,o,associations in [(old,old_out,oa),(new,new_out,na)]:
                        try:m.localize(o,associations)
                        except NotImplementedError:pass
                        else:raise AssertionError('Compressed localize protection lost')
                    localize='nonidentity_rejected_by_both'
                records.append(dict(path=mode,representative_shapes=[list(r.representative_features.shape) for r in new_out['representations']],
                    csr_features_anchors_correlations_ids_exact=True,localize=localize))
    report=dict(passed=True,contract=status,training_entry_guard=training_guard,examples=choices,
        hard_path_regression=records,comparison_atol=0,comparison_rtol=0,protected_source_sha256=freeze,
        optimizer_created=False,optimization_steps=0,real_semantics_claimed=False,
        frozen_revision=base,current_revision=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip())
    write(out/'contract_check.json',report)
    print(json.dumps(dict(passed=True,training_ready=status['semantic_training_ready'],JS=status['pair_js_status'],
        hard_paths_exact=[r['path'] for r in records],optimizer_created=False),indent=2))


if __name__=='__main__':main()

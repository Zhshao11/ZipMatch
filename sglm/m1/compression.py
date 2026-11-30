"""Deterministic CPU reference agglomeration, opt-in and NOT a GPU speed claim."""
from dataclasses import dataclass,asdict
import heapq
import math
import time
import numpy as np
import torch
import torch.nn.functional as F
from ..identity import OriginalFeatureReference
from ..representation_matching import Representation,SupportLayout,IdentityBuilder
from .grid import GridMetadata
from .semantic import SemanticOutput


@dataclass(frozen=True)
class CompressionConfig:
    mode: str
    budget: int
    cell_hw: tuple[int,int] = (8,8)  # actual cell dimensions; 32x32 -> 4x4 cells
    lambda_sem: float = 1.
    uniform_block_hw: tuple[int,int] = (2,2)
    epsilon: float = 1e-8
    high_semantic_edge: float = .5  # diagnostic only, never a hard boundary
    external_quality_weighting: bool = False

    def __post_init__(self):
        if self.mode not in ('identity','uniform','structure','semantic') or type(self.budget)!=int or self.budget<1:
            raise ValueError('Explicit compression mode and positive integer budget required')
        for size in [self.cell_hw,self.uniform_block_hw]:
            if len(size)!=2 or any(type(n)!=int or n<1 for n in size):raise ValueError('Cell/block dimensions must be positive (H,W) integers')
        if not math.isfinite(self.lambda_sem) or self.lambda_sem<0 or not 0<self.epsilon<1 or not 0<=self.high_semantic_edge<=1:
            raise ValueError('Invalid semantic weight, epsilon or diagnostic edge threshold')
        if self.external_quality_weighting:raise NotImplementedError('External quality weighting is not implemented; reference uses unweighted legal soft distributions')


@dataclass
class CompressionResult:
    representation: Representation  # existing v2 object, no parallel representation type
    group_sizes: torch.Tensor  # BxR, positive for compressed modes
    statistics: dict


def _neighbors(mask,grid_hw,cell_hw):
    h,w=grid_hw;ch,cw=cell_hw;edges=[]
    for y in range(h):
        for x in range(w):
            i=y*w+x
            if not mask[i]:continue
            for yy,xx in [(y,x+1),(y+1,x)]:
                if yy<h and xx<w and yy//ch==y//ch and xx//cw==x//cw and mask[yy*w+xx]:
                    edges.append((i,yy*w+xx))
    return edges


def _components(valid_ids,edges):
    parent={i:i for i in valid_ids}
    def root(i):
        while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
        return i
    for i,j in edges:
        a,b=root(i),root(j)
        if a!=b:parent[max(a,b)]=min(a,b)
    return len({root(i) for i in valid_ids})


def _edge_js(p,q):
    mid=(p+q)*.5
    def kl(x):
        active=x>0
        return float(np.sum(x[active]*(np.log(x[active])-np.log(mid[active]))))
    return max(0.,(kl(p)+kl(q))*.5/math.log(2))


def _summary(values):
    return dict(count=len(values),minimum=float(min(values)) if values else None,
        median=float(np.median(values)) if values else None,p90=float(np.percentile(values,90)) if values else None,
        maximum=float(max(values)) if values else None)


def _partition(metric,mask,p,grid_hw,cfg):
    h,w=grid_hw;ch,cw=cfg.cell_hw;ids=np.flatnonzero(mask).tolist()
    edges=_neighbors(mask,grid_hw,cfg.cell_hw);lower=_components(ids,edges)
    if not lower<=cfg.budget<=len(ids):
        raise ValueError(f'Infeasible compression budget: valid_positions={len(ids)}, component_lower_bound={lower}, requested_budget={cfg.budget}')
    if cfg.mode=='uniform':
        if not bool(mask.all()):raise ValueError('Uniform reference requires full valid grid; masks cannot silently trigger adaptive grouping')
        bh,bw=cfg.uniform_block_hw;groups=[]
        for y in range(0,h,bh):
            for x in range(0,w,bw):
                ymax,xmax=min(y+bh,h),min(x+bw,w)
                if y//ch!=(ymax-1)//ch or x//cw!=(xmax-1)//cw:raise ValueError('Uniform block crosses configured spatial cell')
                groups.append([yy*w+xx for yy in range(y,ymax) for xx in range(x,xmax)])
        if len(groups)!=cfg.budget:raise ValueError(f'Uniform block layout gives {len(groups)} representatives, requested {cfg.budget}; no silent budget change')
        return groups,dict(component_lower_bound=lower,valid_positions=len(ids),merges=[],candidate_cost_distribution={},mode='uniform')
    members={i:[i] for i in ids};means={i:metric[i].copy() for i in ids};versions={i:0 for i in ids}
    contacts={i:{} for i in ids};semantic=cfg.mode=='semantic'
    for i,j in edges:
        js=_edge_js(p[i],p[j]) if semantic else 0.
        record=(js,1,int(js>=cfg.high_semantic_edge))
        contacts[i][j]=record;contacts[j][i]=record
    heap=[];candidate_feat=[];candidate_sem=[];candidate_total=[]
    def capacity(i):
        y,x=divmod(i,w);y0=y//ch*ch;x0=x//cw*cw
        return min(ch,h-y0)*min(cw,w-x0)
    def push(a,b):
        a,b=sorted((a,b))
        na,nb=len(members[a]),len(members[b]);delta=na*nb/(na+nb)*float(np.square(means[a]-means[b]).sum())
        feature=delta/(4*capacity(a));semsum,ncontact,nhigh=contacts[a][b]
        sem=semsum/ncontact;total=feature+(cfg.lambda_sem*sem if semantic else 0.)
        candidate_feat.append(feature);candidate_sem.append(sem);candidate_total.append(total)
        heapq.heappush(heap,(total,a,b,versions[a],versions[b],feature,sem,nhigh,ncontact))
    for i,j in edges:push(i,j)
    merges=[]
    while len(members)>cfg.budget:
        if not heap:raise RuntimeError('Legal adjacency exhausted above feasible budget')
        cost,a,b,va,vb,feature,sem,high,ncontact=heapq.heappop(heap)
        if a not in members or b not in members or versions[a]!=va or versions[b]!=vb or b not in contacts[a]:continue
        na,nb=len(members[a]),len(members[b]);means[a]=(means[a]*na+means[b]*nb)/(na+nb)
        members[a]=sorted(members[a]+members.pop(b));means.pop(b)
        merged={}
        for node in sorted((set(contacts[a])|set(contacts[b]))-{a,b}):
            left=contacts[a].get(node,(0.,0,0));right=contacts[b].get(node,(0.,0,0))
            merged[node]=tuple(x+y for x,y in zip(left,right))
            contacts[node].pop(a,None);contacts[node].pop(b,None);contacts[node][a]=merged[node]
        contacts[a]=merged;contacts.pop(b);versions[a]+=1;versions.pop(b)
        merges.append(dict(left_min_id=a,right_min_id=b,size=na+nb,total_cost=cost,feature_cost=feature,
            semantic_cost=sem,contact_edges=ncontact,high_semantic_contact_edges=high))
        for node in sorted(merged):push(a,node)
    return [members[i] for i in sorted(members)],dict(component_lower_bound=lower,valid_positions=len(ids),
        merges=merges,high_semantic_merge_steps=sum(r['high_semantic_contact_edges']>0 for r in merges),
        high_semantic_edges_merged=sum(r['high_semantic_contact_edges'] for r in merges),
        candidate_cost_distribution=dict(feature=_summary(candidate_feat),semantic=_summary(candidate_sem),total=_summary(candidate_total)),
        accepted_cost_distribution={k:_summary([r[k] for r in merges]) for k in ['feature_cost','semantic_cost','total_cost']},
        candidate_statistics_scope='all newly pushed candidate versions, includes later stale heap entries')


class LocalCompressor:
    def __init__(self,config:CompressionConfig):self.config=config;self._identity=IdentityBuilder()

    def __call__(self,reference:OriginalFeatureReference,valid_mask,semantic:SemanticOutput|None=None):
        cfg=self.config;f=reference.descriptors
        b,n,d=f.shape;grid=GridMetadata.from_coordinates(reference.coarse_coordinates);h,w=grid.feature_hw
        if n!=grid.n or valid_mask.shape!=(b,h,w) or valid_mask.dtype!=torch.bool or valid_mask.device!=f.device:
            raise ValueError('Compression descriptor/validity/grid mismatch')
        if not bool(torch.isfinite(f).all()):raise ValueError('Nonfinite original matching descriptors')
        if cfg.mode=='identity':
            if cfg.budget!=n:raise ValueError('Identity budget must equal original slot count; invalid slots remain masked')
            rep=self._identity(reference,valid_mask)
            return CompressionResult(rep,torch.ones(b,n,dtype=torch.long,device=f.device),dict(mode='identity',semantic_executed=False,config=asdict(cfg)))
        if semantic is not None:
            semantic.validate()
            if semantic.grid_metadata!=grid or not torch.equal(semantic.valid_mask,valid_mask.flatten(1)):
                raise ValueError('Semantic output grid/coordinate/validity mismatch with matching grid')
            if semantic.probabilities.device!=f.device:raise ValueError('Semantic/matching feature device mismatch')
        if cfg.mode=='semantic':
            if semantic is None:raise ValueError('Semantic compression requires legal semantics; choose structure explicitly for a nonsemantic control')
            if not bool((~valid_mask.flatten(1)|semantic.available_mask).all()):raise ValueError('Semantic compression has valid members with unavailable semantics')
        # Explicit synchronization boundary. Grouping is a detached CPU float64
        # reference; aggregation below uses ORIGINAL tensors and preserves gradients.
        transfer_begin=time.perf_counter()
        metric=F.normalize(f.detach().double(),dim=-1,eps=cfg.epsilon).cpu().numpy()
        masks=valid_mask.detach().flatten(1).cpu().numpy()
        probabilities=semantic.probabilities.detach().double().cpu().numpy() if cfg.mode=='semantic' else None
        transfer_ms=(time.perf_counter()-transfer_begin)*1000
        grouping_begin=time.perf_counter();partitions=[];diagnostics=[]
        for i in range(b):
            groups,stats=_partition(metric[i],masks[i],None if probabilities is None else probabilities[i],(h,w),cfg)
            partitions.append(groups);diagnostics.append(stats)
        grouping_ms=(time.perf_counter()-grouping_begin)*1000
        layout_begin=time.perf_counter();capacity=max(sum(map(len,g)) for g in partitions)
        # v2's padded CSR supports different active member lengths per batch.
        with torch.inference_mode(False):
            indices=torch.full((b,capacity),-1,dtype=torch.long,device=f.device)
            offsets=torch.zeros(b,cfg.budget+1,dtype=torch.long,device=f.device)
            sizes=torch.empty(b,cfg.budget,dtype=torch.long,device=f.device)
            for i,groups in enumerate(partitions):
                flat=[v for group in groups for v in group]
                lengths=[len(group) for group in groups]
                indices[i,:len(flat)]=torch.tensor(flat,device=f.device)
                sizes[i]=torch.tensor(lengths,device=f.device)
                offsets[i,1:]=sizes[i].cumsum(0)
            support=SupportLayout.checked(indices,offsets,n)
        if f.is_cuda:torch.cuda.synchronize(f.device)
        layout_ms=(time.perf_counter()-layout_begin)*1000
        aggregate_begin=time.perf_counter();representatives=[];anchors=[];fallbacks=[]
        ids=torch.arange(n,device=f.device);xy=torch.stack([ids%w,ids//w],-1).float()
        coords=reference.coarse_coordinates.feature_to_image(xy)
        # Differentiable index_add aggregation; no dense representative x member map.
        for i,groups in enumerate(partitions):
            used=int(offsets[i,-1]);member_ids=indices[i,:used]
            owners=torch.repeat_interleave(torch.arange(cfg.budget,device=f.device),sizes[i])
            values=f[i,member_ids].float()
            sums=torch.zeros(cfg.budget,d,device=f.device).index_add(0,owners,values)
            means=sums/sizes[i,:,None];norms=means.norm(dim=-1,keepdim=True)
            selected=[];zero_groups=[];nearzero=0;allzero=0
            for group_id in torch.where(norms[:,0]<=cfg.epsilon)[0].tolist():
                group=groups[group_id];member=f[i,group].float();good=torch.where(member.norm(dim=-1)>cfg.epsilon)[0]
                nearzero+=1
                if len(good):
                    # Members sorted ascending; first valid norm is deterministic.
                    chosen=group[int(good[0])];selected.append((group_id,chosen))
                else:allzero+=1;zero_groups.append(group_id)
            output=F.normalize(means,dim=-1,eps=cfg.epsilon)
            if selected:
                output=output.clone()
                for group_id,chosen in selected:output[group_id]=F.normalize(f[i,chosen].float(),dim=-1,eps=cfg.epsilon)
            # All-near-zero groups have explicit zero output, not arbitrary direction.
            if zero_groups:output=output.clone();output[zero_groups]=0
            anchor=torch.zeros(cfg.budget,2,device=f.device).index_add(0,owners,coords[member_ids])/sizes[i,:,None]
            representatives.append(output);anchors.append(anchor);fallbacks.append(dict(near_zero_mean=nearzero,member_fallback=len(selected),all_near_zero_zero_output=allzero))
        rep=Representation(torch.stack(representatives).to(f.dtype),torch.stack(anchors),
            torch.ones(b,cfg.budget,dtype=torch.bool,device=f.device),support,reference)
        if f.is_cuda:torch.cuda.synchronize(f.device)
        aggregation_ms=(time.perf_counter()-aggregate_begin)*1000
        rep.validate(strict=True)
        return CompressionResult(rep,sizes,dict(mode=cfg.mode,config=asdict(cfg),grid=asdict(grid),
            per_image=diagnostics,fallbacks=fallbacks,semantic_executed=cfg.mode=='semantic',
            semantic_quality_weighting=False,semantic_space=None if semantic is None else asdict(semantic.semantic_space_metadata),
            timing_ms=dict(detached_transfer_metric=transfer_ms,grouping_cpu=grouping_ms,csr_construction=layout_ms,aggregation=aggregation_ms),
            implementation='CPU float64 heap; CUDA->CPU sync; tensor aggregation on original device; grouping not differentiable',
            determinism='same transferred float64 inputs/CPU implementation: exact groups and min-member-ID ties; upstream cross-device roundoff may reorder near ties'))

"""Fast deterministic 2x2 buckets. No semantics, heaps or dense RxN membership."""
from dataclasses import dataclass,field
import time
import torch
import torch.nn.functional as F
from ..representation_matching import Representation,SupportLayout,IdentityBuilder

@dataclass
class PackedRepresentation:
    representation: Representation
    members: torch.Tensor  # BxRxK original IDs; padded slots -1 (K=1 or <=4)
    member_valid: torch.Tensor
    sizes: torch.Tensor
    original_valid: torch.Tensor  # BxN
    mode: str
    zero_mean_fallbacks: int
    all_zero_groups: int
    build_ms:dict=field(default_factory=dict)

    def validate(self,check_mode='normal'):
        if check_mode not in ('normal','strict'):raise ValueError('Unknown check mode')
        rep=self.representation;rep.validate(strict=check_mode=='strict')
        b,r,_=rep.representative_features.shape;n=rep.support.original_count
        if self.mode not in ('identity','bucket2x2') or self.members.ndim!=3 or self.members.shape[:2]!=(b,r):raise ValueError('Only certified identity/2x2 support packs supported')
        cap=self.members.shape[2]
        if cap!=(1 if self.mode=='identity' else 4) or self.members.dtype!=torch.long or self.member_valid.dtype!=torch.bool or self.member_valid.shape!=self.members.shape:
            raise ValueError('Recovery member capacity/type mismatch')
        if self.sizes.shape!=(b,r) or self.original_valid.shape!=(b,n) or self.original_valid.dtype!=torch.bool:raise ValueError('Member length/validity shapes disagree')
        if any(t.device!=rep.representative_features.device for t in [self.members,self.member_valid,self.sizes,self.original_valid]):raise ValueError('Member device mismatch')
        if self.mode=='identity':rep.require_identity()
        def check(condition,message):
            if check_mode=='strict':
                if not bool(condition):raise ValueError(message)
            else:torch._assert_async(condition,message)
        check(((self.sizes>=0)&(self.sizes<=cap)).all(),'Support size exceeds certified member limit')
        check((self.member_valid==(self.members>=0)).all(),'Padded member IDs must be -1')
        check((~self.member_valid|((self.members>=0)&(self.members<n))).all(),'Member ID outside original grid')
        safe=self.members.clamp(0,n-1);bi=torch.arange(b,device=safe.device)[:,None,None]
        check((~self.member_valid|self.original_valid[bi,safe]).all(),'Recovery member lies in invalid region')
        check((rep.representative_valid_mask==(self.sizes>0)).all(),'Representative validity/size mismatch')
        if self.mode=='bucket2x2':
            check(((rep.support_offsets[:,1:]-rep.support_offsets[:,:-1])==self.sizes).all(),'CSR/member lengths mismatch')
            positions=rep.support_offsets[:,:-1,None]+self.member_valid.cumsum(-1)-1
            padded=torch.cat([rep.support_indices,torch.full((b,1),-1,dtype=torch.long,device=safe.device)],1)
            chosen=padded[bi,positions.clamp(0,padded.shape[1]-1)]
            check((~self.member_valid|(chosen==self.members)).all(),'CSR/member cache contents mismatch')
            h,w=rep.original_feature_reference.coarse_coordinates.feature_hw
            expected=(safe//w//2)*((w+1)//2)+(safe%w//2)
            check((~self.member_valid|(expected==torch.arange(r,device=safe.device)[None,:,None])).all(),'Member crosses its 2x2 bucket')
        if check_mode=='strict':
            if not torch.equal(self.sizes,self.member_valid.sum(-1)):raise ValueError('Member cache length differs')
            for bi in range(b):
                seen=[]
                for i in range(r):
                    st,en=rep.support_offsets[bi,i:i+2].tolist()
                    ids=self.members[bi,i,self.member_valid[bi,i]]
                    if self.mode=='identity' and not bool(rep.representative_valid_mask[bi,i]):continue
                    if not torch.equal(ids,rep.support_indices[bi,st:en]):raise ValueError('CSR/cache mismatch')
                    if bool(rep.representative_valid_mask[bi,i])!=bool(len(ids)):raise ValueError('Empty/invalid representative inconsistent')
                    if bool((ids<0).any() or (ids>=n).any()) or not bool(self.original_valid[bi,ids].all()):raise ValueError('Invalid member index/area')
                    seen.extend(ids.tolist())
                if sorted(seen)!=torch.where(self.original_valid[bi])[0].tolist():raise ValueError('Support overlap/missing members')
        else:
            ok=(self.sizes==self.member_valid.sum(-1)).all()
            torch._assert_async(ok,'Member length/cache mismatch')
        return self

class BucketBuilder:
    def __init__(self,bucket_hw=(2,2)):
        if tuple(bucket_hw)!=(2,2):raise NotImplementedError('This inference backend certifies 2x2 buckets only')
        self.bucket_hw=(2,2);self._cache={}

    def topology(self,h,w,device):
        key=(h,w,str(device))
        if key not in self._cache:
            with torch.inference_mode(False):
                ids=torch.arange(h*w,device=device);y,x=ids//w,ids%w;cols=(w+1)//2
                owners=(y//2)*cols+x//2;r=((h+1)//2)*cols
                order=torch.argsort(owners*(h*w)+ids,stable=True)
                # Padded member map without any RxN dense indicator.
                padded=torch.full((r,4),-1,dtype=torch.long,device=device)
                slot=(y%2)*2+x%2;padded[owners,slot]=ids
                self._cache[key]=(owners,order,padded,r)
        return self._cache[key]

    def build(self,reference,valid_mask,check_mode='normal',profile=False):
        f=reference.descriptors;b,n,d=f.shape;h,w=reference.coarse_coordinates.feature_hw
        if n!=h*w or valid_mask.shape!=(b,h,w) or valid_mask.dtype!=torch.bool or valid_mask.device!=f.device:raise ValueError('Bucket feature/grid/mask mismatch')
        times={}
        def clock():
            if profile and f.is_cuda:torch.cuda.synchronize(f.device)
            return time.perf_counter()
        begin=clock()
        owners,order,base,r=self.topology(h,w,f.device);mask=valid_mask.flatten(1)
        if profile:times['static_indices']=1000*(clock()-begin)
        begin=clock()
        # At most four members: fixed reduction order avoids CUDA atomic
        # scatter_add rounding differences across repeated inference calls.
        bucket_ids=base.clamp_min(0)
        bucket_valid=(base[None]>=0)&mask[:,bucket_ids]
        bucket_features=f[:,bucket_ids].float()
        sums=torch.where(bucket_valid[:,:,:,None],bucket_features,0).sum(2)
        sizes=bucket_valid.sum(-1)
        means=sums/sizes.clamp_min(1)[:,:,None];norm=means.norm(dim=-1);valid=sizes>0
        # Deterministic valid member with nonzero norm, for cancellation/near-zero means.
        possible=(mask&(f.float().norm(dim=-1)>1e-8))
        candidates=torch.where(possible,torch.arange(n,device=f.device)[None],n)
        fallback=torch.full((b,r),n,dtype=torch.long,device=f.device).scatter_reduce(1,owners[None].expand(b,n),candidates,reduce='amin',include_self=True)
        use=valid&(norm<=1e-8)&(fallback<n);allzero=valid&(norm<=1e-8)&(fallback==n)
        bi=torch.arange(b,device=f.device)[:,None]
        alt=F.normalize(f[bi,fallback.clamp_max(n-1)].float(),dim=-1,eps=1e-8)
        features=torch.where(use[:,:,None],alt,F.normalize(means,dim=-1,eps=1e-8))
        features=torch.where((valid&~allzero)[:,:,None],features,0).to(f.dtype)
        ids=torch.arange(n,device=f.device);xy=torch.stack([ids%w,ids//w],-1).float();coords=reference.coarse_coordinates.feature_to_image(xy)
        anchors=(coords[bucket_ids][None]*bucket_valid[:,:,:,None]).sum(2)/sizes.clamp_min(1)[:,:,None]
        if profile:times['aggregation']=1000*(clock()-begin)
        begin=clock()
        # Compact real members within each CSR row; padding is only at batch tails.
        capacity=int(mask.sum(-1).max())
        with torch.inference_mode(False):
            indices=torch.full((b,capacity),-1,dtype=torch.long,device=f.device)
            offsets=torch.cat([torch.zeros(b,1,dtype=torch.long,device=f.device),sizes.cumsum(1)],1)
            for i in range(b):
                selected=order[mask[i,order]]
                indices[i,:len(selected)]=selected
            support=SupportLayout.checked(indices,offsets,n)
        if profile:times['CSR_indices_and_device_transfers']=1000*(clock()-begin)
        begin=clock()
        rep=Representation(features,anchors,valid,support,reference)
        members=base[None].expand(b,-1,-1)
        member_valid=(members>=0)&mask[bi[:,:,None],members.clamp_min(0)]
        members=torch.where(member_valid,members,-1)
        result=PackedRepresentation(rep,members,member_valid,sizes,mask,'bucket2x2',int(use.sum()),int(allzero.sum()),times)
        result.validate(check_mode)
        if profile:times['member_pack_and_checks']=1000*(clock()-begin)
        return result

    def __call__(self,reference,valid_mask):return self.build(reference,valid_mask).representation

class IdentityPackBuilder:
    def __init__(self):self.builder=IdentityBuilder()
    def build(self,reference,valid_mask,check_mode='normal',profile=False):
        rep=self.builder(reference,valid_mask);b,n,_=reference.descriptors.shape
        ids=torch.arange(n,device=reference.descriptors.device)[None,:,None].expand(b,-1,-1)
        valid=valid_mask.flatten(1)
        pack=PackedRepresentation(rep,torch.where(valid[:,:,None],ids,-1),valid[:,:,None],valid.long(),valid,'identity',0,0)
        return pack.validate(check_mode)

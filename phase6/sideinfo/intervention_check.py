"""Independent local/remote FP8 intervention check on actual checkpoint expert weights."""
from types import SimpleNamespace
import torch
import numpy as np
from safetensors import safe_open
from layer import Forward,ARMS
from shared import CACHE4,HERE,OUT,read,write,filehash
from prediction_fit import load
import torch.nn.functional as F

def independent_fp8(x):
    # Scalar E4M3FN nearest-even in sign/magnitude index, independent of torch's cast/decoder.
    pos=np.arange(127,dtype=np.int32);exp=pos>>3;man=pos&7
    grid=np.where(exp==0,man/8*2.**-6,(1+man/8)*np.exp2(exp-7))
    values=x.float().numpy().reshape(-1,128)
    mx=np.max(np.abs(values),axis=1)
    scale=np.where(mx==0,1,np.maximum(mx/448.,2**-24)).astype('f2').astype('f4')
    mag=np.abs(values)/scale[:,None]
    hi=np.clip(grid.searchsorted(mag),0,126);lo=np.maximum(hi-1,0)
    dh=np.abs(mag-grid[hi]);dl=np.abs(mag-grid[lo])
    take=(dh<dl)|((dh==dl)&(hi%2==0))
    chosen=grid[np.where(take,hi,lo)]*np.sign(values)*scale[:,None]
    return torch.from_numpy(chosen.astype('f4').reshape(x.shape)).bfloat16()

@torch.inference_mode()
def main():
    torch.set_num_threads(1);l=5;t=load('dev',l);x=t['h'][:5].contiguous()
    names=read(CACHE4/'model.safetensors.index.json')['weight_map']
    def tensor(k):
        k=f'model.layers.{l}.mlp.'+k
        with safe_open(str(CACHE4/names[k]),framework='pt') as f:return f.get_tensor(k)
    gate=tensor('gate.weight')
    def expert(e):
        p=[tensor(f'experts.{e}.{j}_proj.weight') for j in ('gate','up','down')]
        return lambda x:F.linear(F.silu(F.linear(x,p[0]))*F.linear(x,p[1]),p[2])
    logits=F.linear(x,gate);sort=torch.softmax(logits.float(),-1).topk(8,dim=-1)
    g=sort.values
    norm=read(CACHE4/'config.json').get('norm_topk_prob',False)
    if norm:g/=g.sum(-1,keepdim=True)
    g=g.bfloat16();ids=sort.indices
    selected=set(ids.flatten().tolist())
    block=SimpleNamespace(gate=lambda x:F.linear(x,gate),experts=[expert(e) if e in selected else None for e in range(64)],top_k=8,norm_topk_prob=norm)
    full={};raw={};stats={}
    decoded=independent_fp8(x)
    for k in ('bf16_grouped','fp8_grouped'):
        st=Forward(next(a for a in ARMS if a.name==k),torch.ones(1,len(x),dtype=torch.bool))
        actual,_=st.run(block,x[None,:,:])
        slot=torch.empty(len(x),8,2048,dtype=x.dtype)
        for e in selected:
            ri,si=torch.where(ids==e)
            h=x[ri].clone()
            remote=ri%8!=e//8
            if k=='fp8_grouped':h[remote]=decoded[ri[remote]]
            slot[ri,si]=block.experts[e](h)*g[ri,si,None]
        total=torch.zeros_like(x,dtype=torch.float32)
        for i in range(len(x)):
            for rank in range(8):
                take=ids[i]//8==rank
                if take.any():total[i]+=slot[i,take].float().sum(0).bfloat16().float()
        raw[k]=slot;full[k]=total.bfloat16()
        assert torch.equal(full[k],actual[0]),float((full[k].float()-actual[0].float()).abs().max())
        stats[k]=dict(direct_outputs_match=True,dispatch_bytes=sum(st.layers[0]['dispatch_bytes']),return_bytes=sum(st.layers[0]['return_bytes']))
    remote=ids//8!=torch.arange(len(x))[:,None]%8
    delta=(raw['fp8_grouped'].float()-raw['bf16_grouped'].float())
    stats['local_slots']=int((~remote).sum());stats['remote_slots']=int(remote.sum())
    stats['changed_local_slots']=int((delta[~remote]!=0).any(1).sum())
    stats['changed_remote_slots']=int((delta[remote]!=0).any(1).sum())
    stats['remote_slot_relative_rms']=float(delta[remote].square().sum().div(raw['bf16_grouped'][remote].float().square().sum()).sqrt())
    assert stats['local_slots'] and stats['changed_local_slots']==0 and stats['changed_remote_slots']==stats['remote_slots']
    write(OUT/'intervention_check.json',dict(layer=l,source=filehash(HERE/'intervention_check.py'),implementation={k:filehash(HERE/k) for k in ('layer.py','protocol.py')},result=stats))
if __name__=='__main__':main()

"""Two physical-process FP8 dispatch packet gate on CPU/Gloo or CUDA/NCCL. No timing claim."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import numpy as np
import torch
import torch.distributed as dist
from safetensors.torch import load_file,save_file
from shared import HERE,OUT,read,write,filehash
from protocol import encode,decode,fp8,reconstruct

FIX=HERE/'transport-fixture'
def digest(t):
    if isinstance(t,torch.Tensor):t=t.detach().cpu().contiguous().view(torch.uint8).numpy()
    return hashlib.sha256(np.ascontiguousarray(t).tobytes()).hexdigest()

def prepare():
    from prediction_fit import load
    t=load('dev',5);E=t['experts'].long();gate=t['gates'];x=t['h'];ans={}
    FIX.mkdir(exist_ok=True)
    for rank in (0,1):
        peer=1-rank
        valid=torch.where((torch.arange(len(E))%8==rank)&(E//8==peer).any(1))[0][:8-3*rank]
        rows=[];packs=[]
        shard={'hidden':x[valid].contiguous(),'eid':torch.full((len(valid),8),-1),'gate':torch.zeros(len(valid),8,dtype=torch.bfloat16),'rows':valid}
        for j,r in enumerate(valid):
            keep=E[r]//8==peer;e=E[r][keep][None,:];g=gate[r][keep][None,:];k=e.shape[1]
            shard['eid'][j,:k]=e[0];shard['gate'][j,:k]=g[0]
            wire=encode(x[r:r+1],e,g,g[:,:0],r[None],torch.tensor([peer]),5,'fp8')
            _,_,rx,e2,g2,_=decode(wire,5,2048,64)
            rows.append(dict(token=int(r),size=wire.size,wire=digest(wire),received_h=digest(rx),received_gate=digest(g2),received_eid=digest(e2)))
            packs.append(wire.flatten())
        assert len(valid)==8-3*rank
        p=FIX/f'home{rank}.safetensors';save_file(shard,str(p));ans[str(rank)]=dict(expected=rows,complete=digest(np.concatenate(packs)),local_inputs=filehash(p))
    write(FIX/'oracle.json',dict(layer=5,width=2048,ranks=2,source='Phase 4 grouped-BF16 OLMoE development capture; two of eight virtual owners mapped to two physical ranks for this test.',cases=ans))

def device_pack(x,e,g,token,peer):
    # All data bytes are produced on the selected backend. CPU scalar header planning is explicit.
    code,sc=fp8(x[None]);k=len(e);meta=bytes([*int(token).to_bytes(4,'little'),*peer.to_bytes(2,'little'),
            *(token%8).to_bytes(2,'little'),5,2,k,0,0,8,0,0])
    h=torch.tensor(list(meta),dtype=torch.uint8,device=x.device)
    v=lambda t:t.contiguous().view(torch.uint8).flatten()
    return torch.cat((h,e.byte(),v(g),v(code),v(sc)))

def device_receive(w,peer,rank):
    # The small header is inspected by the host here, outside any GPU throughput benchmark.
    header=bytes(w[:16].cpu().tolist());token=int.from_bytes(header[:4],'little');k=header[10]
    assert token%8==peer and int.from_bytes(header[4:6],'little')==rank and int.from_bytes(header[6:8],'little')==peer
    assert header[8:10]==bytes([5,2]) and 1<=k<=8 and header[11:]==bytes([0,0,8,0,0])
    size=16+3*k+2048+32;p=16+3*k
    clone=lambda a,b,d:w[a:b].clone().view(d)
    e=clone(16,16+k,torch.uint8).long()
    g=clone(16+k,p,torch.bfloat16)
    x=reconstruct(clone(p,p+2048,torch.uint8)[None],clone(p+2048,size,torch.float16)[None])
    assert bool((e//8==rank).all())
    return size,dict(token=token,size=size,wire=digest(w[:size]),received_h=digest(x),received_gate=digest(g),received_eid=digest(e))

def worker(backend,path):
    rank=int(os.environ['RANK']);peer=1-rank;assert int(os.environ['WORLD_SIZE'])==2
    if backend=='nccl':
        idx=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(idx);dev=torch.device('cuda',idx)
        if torch.cuda.get_device_capability(idx)<(8,0):raise RuntimeError('Use a supported SM80+ GPU')
    else:dev=torch.device('cpu')
    torch.set_num_threads(1);dist.init_process_group(backend)
    manifest=read(FIX/'oracle.json');cases=manifest['cases'];p=FIX/f'home{rank}.safetensors'
    assert filehash(p)==cases[str(rank)]['local_inputs']
    d=load_file(str(p));rows=d['rows'].tolist()
    wire=[]
    for i,r in enumerate(rows):
        keep=d['eid'][i]>=0
        wire.append(device_pack(d['hidden'][i].to(dev),d['eid'][i][keep].to(dev),d['gate'][i][keep].to(dev),r,peer))
    records=[]
    for test in ('normal','reverse','empty_source1'):
        tx=wire[::-1] if test=='reverse' else ([] if test=='empty_source1' and rank==1 else wire)
        packed=torch.cat(tx) if tx else torch.empty(0,dtype=torch.uint8,device=dev)
        sizes=torch.zeros(2,dtype=torch.int64,device=dev);sizes[peer]=len(packed)
        inbox=torch.empty_like(sizes);dist.all_to_all_single(inbox,sizes)
        out_sizes=sizes.cpu().tolist();in_sizes=inbox.cpu().tolist();assert in_sizes[rank]==0 and out_sizes[rank]==0
        rx=torch.empty(sum(in_sizes),dtype=torch.uint8,device=dev)
        dist.all_to_all_single(rx,packed,output_split_sizes=in_sizes,input_split_sizes=out_sizes)
        cursor=0;seen=[]
        while cursor<len(rx):
            n,row=device_receive(rx[cursor:],peer,rank);cursor+=n;seen.append(row)
        assert cursor==len(rx)
        want=cases[str(peer)]['expected']
        if test=='reverse':want=want[::-1]
        if test=='empty_source1' and peer==1:want=[]
        assert seen==want
        records.append(dict(scenario=test,tx_bytes=len(packed),rx_bytes=len(rx),rows=len(seen),received_sha256=digest(rx)))
    data=dict(rank=rank,device=str(dev),backend=backend,torch=str(torch.__version__),measurements=records)
    if backend=='nccl':
        data.update(device_name=torch.cuda.get_device_name(dev),p2p=bool(torch.cuda.can_device_access_peer(dev.index,peer)))
    ranks=[None,None];dist.all_gather_object(ranks,data);dist.destroy_process_group()
    if rank==0:
        write(path,dict(passed=True,ranks=ranks,source=filehash(HERE/'transport.py'),fixture=filehash(FIX/'oracle.json'),
               overhead='Two int64 sizes per rank per phase; 16 off-rank application count bytes across the pair. Runtime framing unmeasured.'))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('job',choices=['prepare','gloo','nccl']);p.add_argument('--out',type=Path)
    args=p.parse_args()
    if args.job=='prepare':prepare()
    else:worker(args.job,args.out or OUT/f'transport-{args.job}.json')

"""Known-split physical all-to-all experiment. Return transfer overlaps identical home-side work."""
from pathlib import Path
from time import perf_counter
import argparse,json,os,random
import numpy as np
import torch
import torch.distributed as dist
from adapter import HERE,ROOT,shared,register,ALIASES
from device_codec import Phase6Codec,Host6,build_id,sha
from cuda_codec import CudaCodec
from dist_runner import CpuCodec

def sizes(src,world,n,layout):
    peers=[j for j in range(world) if j!=src]
    if layout=='hot':peers=[0 if src else 1]
    return [0 if j not in peers else n//len(peers)+int(peers.index(j)<n%len(peers)) for j in range(world)]
def weight(shape,seed,dev):
    return (torch.randn(shape,generator=torch.Generator().manual_seed(seed))*shape[-1]**-.5).bfloat16().to(dev)
class Workload:
    def __init__(self,rank,world,n,d,layout,dev):
        self.rank=rank;self.world=world;self.dev=dev;self.d=d
        ns=sizes(rank,world,n,layout);nr=[sizes(j,world,n,layout)[rank] for j in range(world)]
        self.ns,self.nr=ns,nr
        # Multiple destinations may visit the same home token. Fixed plans permit empty destinations.
        t=max(ns);self.t=t
        row=torch.cat([torch.arange(k,device=dev) for k in ns]);self.row=row
        self.peer=torch.repeat_interleave(torch.arange(world,device=dev),torch.tensor(ns,device=dev))
        self.h=weight((t,d),6000+rank,dev)
        self.ids=(self.peer*2+(row%2)).long();self.g=(.2+.06*(row%5)).bfloat16()
        self.send=self.dispatch(row)
        self.received=self.send.new_empty(sum(nr),self.send.shape[1])
        self.ix=torch.full((t,world),-1,dtype=torch.int32,device=dev)
        self.ix[row,self.peer]=torch.arange(n,device=dev,dtype=torch.int32)
        self.home=torch.full((t,),rank,device=dev,dtype=torch.int32)
        self.A=weight((d,64),6100+rank,dev);self.B=weight((64,d),6200+rank,dev)
        self.w={key:weight(shape,6300+i,dev).float() for i,(key,shape) in enumerate([('V',(d,32)),('C',(world*2,32,32)),('U',(32,d)),('b',(world*2,d))])}
        self.comm=torch.cuda.Stream(device=dev) if dev.type=='cuda' else None
    def dispatch(self,row):
        # Fixed one-slot synthetic dispatch: genuine variable record contents, one id and BF16 gate.
        h=self.h[row];wire=torch.zeros(len(row),16+3+2*self.d,dtype=torch.uint8,device=self.dev)
        shared.write_int(wire,0,row*self.world+self.rank,4);shared.write_int(wire,4,self.peer,2)
        shared.write_int(wire,6,self.rank,2);wire[:,8]=0;wire[:,9]=1;shared.write_int(wire,12,self.d,2)
        wire[:,16]=self.ids.byte();wire[:,17:19]=self.g.contiguous().view(torch.uint8).reshape(-1,2)
        wire[:,19:]=h.contiguous().view(torch.uint8);return wire
    def expert(self,x):return ((x@self.A).relu()@self.B)
    def pred(self,x,ids,g,row=None):
        z=x.float()@self.w['V'];z=z if row is None else z[row]
        latent=torch.bmm(z.unsqueeze(1),self.w['C'][ids]).squeeze(1)*g[:,None].float()
        return latent@self.w['U']+self.w['b'][ids]*g[:,None].float()
    def run(self,c,predict,overlap,check=False):
        dev=self.dev;cuda=dev.type=='cuda'
        def event():
            if cuda:
                e=torch.cuda.Event(enable_timing=True);e.record();return e
            return perf_counter()
        def dur(a,b):return a.elapsed_time(b)*1000 if cuda else (b-a)*1e6
        state=c.state(sum(self.nr))
        if cuda:torch.cuda.synchronize(dev);torch.cuda.reset_peak_memory_stats(dev)
        dist.barrier();start=perf_counter();begin=event()
        dist.all_to_all_single(self.received,self.send,self.nr,self.ns)
        dc=event()
        recv=self.received;tag=shared.u32(recv,0).int();send=shared.u16(recv,4).int()
        ids=recv[:,16].long();g=recv[:,17:19].clone(memory_format=torch.contiguous_format).view(torch.bfloat16).reshape(-1)
        hidden=recv[:,19:].clone(memory_format=torch.contiguous_format).view(torch.bfloat16);slot=torch.arange(len(tag),device=dev,dtype=torch.int32)
        y=self.expert(hidden)*g[:,None]
        sp=self.pred(hidden,ids,g) if predict else None
        wire=c.encode(y,tag,send,0,prediction=sp,slots=slot,state=state) if len(tag) else torch.empty(0,c.packet_bytes,dtype=torch.uint8,device=dev)
        rx=self.send.new_empty((sum(self.ns),c.packet_bytes));encoded=event()
        if cuda:
            self.comm.wait_stream(torch.cuda.current_stream(dev))
            with torch.cuda.stream(self.comm):
                link0=event()
                work=dist.all_to_all_single(rx,wire,self.ns,self.nr,async_op=True);work.wait()
                link1=event()
            if not overlap:torch.cuda.current_stream(dev).wait_event(link1)
        else:
            link0=event();work=dist.all_to_all_single(rx,wire,self.ns,self.nr,async_op=True)
            if not overlap:work.wait()
        own=self.expert(self.h);hp=self.pred(self.h,self.ids,self.g,self.row) if predict else None;ready=event()
        if cuda:torch.cuda.current_stream(dev).wait_event(link1)
        else:work.wait();link1=event()
        available=event();out=c.combine(rx,self.ix,own,prediction=hp,home_ids=self.home);end=event()
        if cuda:torch.cuda.synchronize(dev)
        elapsed=(perf_counter()-start)*1e6
        if check:
            assert torch.equal(shared.u32(rx,0).long(),self.row*self.world+self.rank)
            assert torch.equal(shared.u16(rx,4).long(),self.peer)
        stats=[elapsed,dur(begin,dc),dur(dc,encoded),dur(link0,link1),dur(ready,available),dur(available,end),
               float(wire.nbytes),float(self.send.nbytes),torch.cuda.max_memory_allocated(dev) if cuda else 0]
        return out,rx,stats
def main():
    p=argparse.ArgumentParser();p.add_argument('--backend',choices=['nccl','gloo'],required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--device-gates',type=Path);p.add_argument('--rank-gate',type=Path);p.add_argument('--width',type=int,nargs='+',default=[1024,2048,7168])
    p.add_argument('--messages',type=int,nargs='+',default=[1,8,96,1024]);p.add_argument('--warmup',type=int,default=8);p.add_argument('--reps',type=int,default=31)
    p.add_argument('--candidate',nargs='+',default=['grouped_bf16','rotated2','wide3_plain','rotated_dual','shared32_single','shared32_fit4_single'])
    a=p.parse_args();register();rank=int(os.environ['RANK']);world=int(os.environ['WORLD_SIZE']);loc=int(os.environ['LOCAL_RANK'])
    if min(a.width)<=0 or any(x%256 for x in a.width) or min(a.messages)<1 or a.warmup<1 or a.reps<2:raise ValueError('Invalid dimensions or repetition count')
    gpu=a.backend=='nccl';dev=torch.device('cuda',loc) if gpu else torch.device('cpu');torch.set_num_threads(1)
    if gpu:
        torch.cuda.set_device(dev);torch.backends.cuda.matmul.allow_tf32=False
        from dist_runner import software
        gate=json.loads((a.device_gates/f'gpu{loc}.json').read_text());rg=json.loads(a.rank_gate.read_text())
        assert gate['passed'] and gate['backend']==str(dev) and gate['source']==build_id() and gate['gpu']==torch.cuda.get_device_name(dev)
        assert rg['passed'] and rg['backend']=='nccl' and rg['world']==world and rg['source_sha256']==software('nccl') and set(a.candidate)<=set(rg['cases'])
    dist.init_process_group(a.backend);records=[]
    try:
        for d in a.width:
            for n in a.messages:
                for layout in ('balanced','hot'):
                    w=Workload(rank,world,n,d,layout,dev)
                    codecs={}
                    for k in a.candidate:
                        if gpu:codecs[k]=Phase6Codec(ALIASES[k],d,world,dev) if k in ALIASES else CudaCodec(k,d,world,dev)
                        else:codecs[k]=CpuCodec(k,d,world)
                        y0,r0,_=w.run(codecs[k],k.startswith('shared32'),False,True)
                        y1,r1,_=w.run(codecs[k],k.startswith('shared32'),True,True)
                        assert torch.equal(y0,y1) and torch.equal(r0,r1)
                    rng=random.Random(61401);cohort={(k,o):[] for k in a.candidate for o in (False,True)}
                    for rep in range(a.reps+a.warmup):
                        order=list(cohort);rng.shuffle(order)
                        for k,ov in order:
                            out,wire,s=w.run(codecs[k],k.startswith('shared32'),ov)
                            data=torch.tensor(s,dtype=torch.float64,device=dev);dist.all_reduce(data,op=dist.ReduceOp.MAX)
                            if rep>=a.warmup:cohort[k,ov].append(data.tolist())
                    for (k,o),vals in cohort.items():
                        records.append(dict(width=d,messages_per_sending_home=n,load=layout,arm=k,overlap=o,
                            raw_max_rank_samples=vals,p50=np.median(vals,axis=0).tolist(),p95=np.percentile(vals,95,axis=0).tolist()))
        if rank==0:
            shared.save_json(a.output,dict(backend=a.backend,source=sha(__file__),world=world,
                scope='Synthetic private width-64 expert surrogate, known split sizes, real dispatch and return records. CPU async intervals include scheduling. No full model.',
                columns=['full_host_us','dispatch_us','remote_expert_predict_encode_us','return_timeline_us','join_after_home_work_us','combine_us','max_rank_return_B','max_rank_dispatch_B','peak_allocated_B'],
                seed=61401,warmups=a.warmup,repeats=a.reps,rows=records))
    finally:dist.destroy_process_group()
if __name__=='__main__':main()

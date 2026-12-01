"""Actual sequence-parallel requests with expert-parallel BF16 MLPs and two physical collectives per MoE."""
import argparse
from contextlib import nullcontext
from pathlib import Path
from types import MethodType
from time import perf_counter
import os
import sys
import torch
import torch.distributed as dist
import torch.nn.functional as F
from transformers import AutoTokenizer
from safetensors.torch import load_file
from shared import ROOT,ARMS,read,save_json,weight_path,file_sha
from dist_runner import CpuCodec, FloatResidual, Timer,stage,software,percentile

def load_cpu(arch,cache):
    if arch=="olmoe":
        from evaluate import load_model
        return load_model(cache,torch.device("cpu"))
    import granite_native
    granite_native.CACHE=cache
    return granite_native.load()

def gates(block,h,arch):
    if arch=="olmoe":
        from communication import route
        logits=block.gate(h)
        w,e=route(block,logits,h.dtype)
    else:
        logits=block.router.layer(h).float()
        top,e=logits.topk(block.router.top_k,dim=1)
        w=top.softmax(1).type_as(h)
    return e,w,logits

class Live:
    """Index token p on home rank i by p*world+i. Each rank owns one contiguous expert shard."""
    def __init__(self,model,arch,rank,world,device):
        self.world=world;self.rank=rank;self.layers=list(model.model.layers);self.device=device
        self.arch=arch
        self.E=model.config.num_experts if arch=="olmoe" else model.config.num_local_experts
        self.width=model.config.hidden_size
        assert self.E%world==0
        self.lo=rank*(self.E//world);self.hi=self.lo+self.E//world
        self.probes=[]
        for l,layer in enumerate(self.layers):
            b=layer.mlp if arch=="olmoe" else layer.block_sparse_moe
            if arch=="olmoe":b.experts=torch.nn.ModuleList(list(b.experts)[self.lo:self.hi])
            else:
                for mod in (b.input_linear,b.output_linear):
                    mod.weight=torch.nn.Parameter(mod.weight[self.lo:self.hi],requires_grad=False)
                    mod.num_experts=self.hi-self.lo
            def wrapped(block,x,layer_index=l):return self.forward(block,x,layer_index)
            b.forward=MethodType(wrapped,b)
        model.to(device)
    def arm(self,name):
        self.name=name;self.predict=name.startswith("shared32") or name=="fp32_predict"
        self.probes=[load_file(str(weight_path(self.arch,l)),device=str(self.device)) for l in range(len(self.layers))] if self.predict else []
        if name.startswith("fp32_"):self.codec=FloatResidual(self.width,self.world)
        elif self.device.type=="cpu":self.codec=CpuCodec(name,self.width,self.world)
        else:
            sys.path.insert(0,str(ROOT/"phase5"));from cuda_codec import CudaCodec
            self.codec=CudaCodec(name,self.width,self.world,self.device)
    def begin(self,n,record):
        self.timer=Timer(self.device);self.routes=[];self.stats=[];self.record=record
        self.state=self.codec.state(n*(self.world-1))
        self.tag=torch.arange(n,device=self.device)*self.world+self.rank
    def forward(self,block,x,layer):
        h=x.flatten(0,1);e,g,logits=gates(block,h,self.arch)
        if self.record:self.routes.append(e.detach())
        def experts(h,ids,gates):
            # Batch each local expert across both own requests and remote dispatches.
            slot=torch.zeros((*ids.shape,h.shape[1]),dtype=h.dtype,device=h.device)
            key=(ids.to(torch.int32)+1)*(gates!=0)
            selected=key.cpu()
            for local_i in range(self.hi-self.lo):
                rows,j=torch.where(selected==self.lo+local_i+1)
                if not len(rows):continue
                rows,j=rows.to(h.device),j.to(h.device)
                if self.arch=="olmoe":v=block.experts[local_i](h[rows])
                else:
                    left,right=F.linear(h[rows],block.input_linear.weight[local_i]).chunk(2,-1)
                    v=F.linear(block.activation(left)*right,block.output_linear.weight[local_i])
                slot[rows,j]=v*gates[rows,j,None]
            y=torch.zeros_like(h,dtype=torch.float32)
            for j in range(ids.shape[1]):y+=slot[:,j].float()
            return y.bfloat16()
        y,_,bytes_=stage(self.codec,self.name,self.state,dict(h=h,ids=e,gates=g,tokens=self.tag),
                    self.probes[layer] if self.predict else None,layer,self.rank,self.world,self.E,
                    self.timer,False,False,expert_fn=experts)
        self.stats.append(bytes_)
        return y.reshape_as(x),logits

def barrier(device):
    if device.type=="cuda":torch.cuda.synchronize(device)
    dist.barrier()
    if device.type=="cuda":torch.cuda.synchronize(device)

def workload(path,cache,rank,world,B,L):
    tok=AutoTokenizer.from_pretrained(cache,local_files_only=True)
    data=read(path)["items"]; prompts=[];labels=[];ids=[]
    for item in data:
        tokens=tok(item["text"],add_special_tokens=False)["input_ids"]
        if len(tokens)>=L+1:
            prompts.append(tokens[:L]);labels.append(tokens[1:L+1]);ids.append(item["id"])
        if len(prompts)==B*world:break
    if len(prompts)!=B*world:raise ValueError("Insufficient documents long enough for this workload")
    return torch.tensor(prompts[rank::world]),torch.tensor(labels[rank::world]),ids[rank::world]

def route_counts(routes,refs):
    curr,base=torch.stack(routes),torch.stack(refs)
    retained=(curr[:,:,:,None]==base[:,:,None,:]).any(-1)
    return [int((~retained).sum()),retained.numel()]

def version(backend):
    return dict(protocol=software(backend),inference=file_sha(Path(__file__)))

@torch.inference_mode()
def main():
    a=argparse.ArgumentParser();a.add_argument("--architecture",required=True,choices=["olmoe","granite"])
    a.add_argument("--backend",required=True,choices=["gloo","nccl"]);a.add_argument("--checkpoint",type=Path,required=True)
    a.add_argument("--documents",type=Path,default=ROOT/"phase4/results/dev.json")
    a.add_argument("--batch-per-rank",type=int,default=1);a.add_argument("--prompt",type=int,default=12)
    a.add_argument("--generate",type=int,default=3);a.add_argument("--warmup",type=int,default=5);a.add_argument("--reps",type=int,default=20)
    a.add_argument("--mode",choices=["quality","bench"],default="quality");a.add_argument("--out",type=Path,required=True)
    a.add_argument("--gate",type=Path,required=True,help="independent envelope/algorithm gate for same architecture/backend/world")
    a.add_argument("--quality-gate",type=Path,help="directory of completed same-workload live quality reports")
    a.add_argument("--candidate",nargs="+",default=["grouped_bf16","fitted2","rotated_dual","shared32_plain","shared32_single"])
    v=a.parse_args(); assert v.prompt>=2 and v.generate>=2 and v.reps>=1 and v.warmup>=1
    assert set(v.candidate)<=set(ARMS)
    torch.set_num_threads(1);rank=int(os.environ["RANK"]);world=int(os.environ["WORLD_SIZE"])
    device=torch.device("cpu") if v.backend=="gloo" else torch.device("cuda",int(os.environ["LOCAL_RANK"]))
    if device.type=="cuda":torch.cuda.set_device(device);torch.backends.cuda.matmul.allow_tf32=False
    dist.init_process_group(v.backend)
    try:
        gate=read(v.gate);assert gate["passed"] and gate["backend"]==v.backend and gate["world"]==world
        assert gate["source_sha256"]==software(v.backend) and gate["model"]==v.architecture and set(v.candidate)<=set(gate["cases"])
        if device.type=="cuda": assert gate["rank_devices"][rank]["device"]==torch.cuda.get_device_name(device)
        x,labels,docids=workload(v.documents,v.checkpoint,rank,world,v.batch_per_rank,v.prompt)
        x,labels=x.to(device),labels.to(device);model=load_cpu(v.architecture,v.checkpoint)
        bench=v.mode=="bench";gc=None;quality={}
        stamp=dict(software=version(v.backend),ep_gate=file_sha(v.gate),torch=torch.__version__,backend=v.backend,
                   world=world,model=v.architecture,checkpoint_index_sha256=file_sha(v.checkpoint/"model.safetensors.index.json"),
                   checkpoint_config_sha256=file_sha(v.checkpoint/"config.json"),documents_sha256=file_sha(v.documents),
                   local_ids=docids,prompt=v.prompt,generate=v.generate,batch=v.batch_per_rank)
        if bench:
            if not v.quality_gate:raise ValueError("--quality-gate required")
            prior=read(v.quality_gate/f"rank{rank}.json")
            assert prior["passed"] and prior["settings"]==stamp and set(v.candidate)<=set(prior["quality"])
        else:
            # Native oracle runs before trimming rank-external experts; references never enter codec or payload.
            model.to(device); hooks=[];native_routes=[]
            for l in model.model.layers:
                b=l.mlp if v.architecture=="olmoe" else l.block_sparse_moe
                def capture(mod,inputs,result):
                    logits=result[1];top=logits.float().softmax(1).topk(8,dim=1).indices if v.architecture=="olmoe" else logits.topk(8,dim=1).indices
                    native_routes.append(top)
                hooks.append(b.register_forward_hook(capture))
            ref=model(x,use_cache=False).logits.float()
            for h in hooks:h.remove()
            native_ids=x;native_cache=None;native_tokens=[]
            for step in range(v.generate):
                predicted=model(native_ids,past_key_values=native_cache,use_cache=True)
                native_cache=predicted.past_key_values
                native_ids=predicted.logits[:,-1].argmax(-1,keepdim=True)
                native_tokens.append(native_ids)
            native_tokens=torch.cat(native_tokens,1)
            del native_cache,predicted
            model.to("cpu")
            if device.type=="cuda":torch.cuda.empty_cache()
            quality["native"]=dict(nll=float(F.cross_entropy(ref.flatten(0,1),labels.flatten())),
                correct=int((ref.argmax(-1)==labels).sum()),tokens=labels.numel(),generated_token_ids_by_sequence=native_tokens.cpu().tolist())
        engine=Live(model,v.architecture,rank,world,device);results={};passed=True
        cases=list(dict.fromkeys(["grouped_bf16",*v.candidate]+([] if bench else ["fp32_residual"])))
        grouped_ref=None
        for c in cases:
            engine.arm(c);per_rep=[];routes=None;reference_times=None
            for rep in range(v.warmup+v.reps if bench else 1):
                cache=None;ids=x;tokens=[];ts=[];bytes_=[];stages=[];peak_state=0;prefill_logits=None
                if device.type=="cuda":torch.cuda.reset_peak_memory_stats(device)
                barrier(device);wall=perf_counter()
                for step in range(v.generate):
                    start=perf_counter();engine.begin(ids.numel(),not bench and step==0)
                    out=model(ids,use_cache=True,past_key_values=cache)
                    ids=out.logits[:,-1].argmax(-1,keepdim=True);cache=out.past_key_values
                    if device.type=="cuda":torch.cuda.synchronize(device)
                    ts.append((perf_counter()-start)*1000);bytes_.extend(engine.stats)
                    stages.append(engine.timer)
                    peak_state=max(peak_state,engine.state.nbytes if engine.state is not None else 0)
                    if not bench:
                        tokens.append(ids.detach())
                        if step==0:prefill_logits=out.logits.float();routes=engine.routes
                latency=(perf_counter()-wall)*1000
                stages=[t.read() for t in stages]
                metric=[latency,*ts]
                if device.type=="cuda":metric.append(torch.cuda.max_memory_allocated(device))
                t=torch.tensor(metric,dtype=torch.float64,device=device);dist.all_reduce(t,op=dist.ReduceOp.MAX)
                dp=sum(b["outbound_dispatch_bytes"] for b in bytes_);rt=sum(b["outbound_return_bytes"] for b in bytes_)
                ct=sum(b["count_exchange_user_bytes"] for b in bytes_)
                stage_totals={k:sum(t.get(k,0.) for t in stages) for k in set().union(*(x.keys() for x in stages))}
                # A rank with no packets may have no events for optional stages.
                others=[None]*world;dist.all_gather_object(others,sorted(stage_totals))
                names=sorted(set().union(*others));vals=torch.tensor([stage_totals.get(k,0.) for k in names],device=device,dtype=torch.float64)
                dist.all_reduce(vals,op=dist.ReduceOp.MAX)
                if not bench:
                    assert torch.isfinite(prefill_logits).all()
                    if c=="grouped_bf16":grouped_ref=prefill_logits
                    if c=="fp32_residual":passed &= torch.equal(prefill_logits,grouped_ref)
                    er=prefill_logits-ref
                    quality[c]=dict(nll=float(F.cross_entropy(prefill_logits.flatten(0,1),labels.flatten())),
                        correct=int((prefill_logits.argmax(-1)==labels).sum()),tokens=labels.numel(),
                        ref_logit_squared_error=float(er.double().square().sum()),logit_elements=er.numel(),
                        logit_rmse=float(er.double().square().mean().sqrt()),routing_missed_and_total=route_counts(routes,native_routes),
                        generated_token_ids_by_sequence=torch.cat(tokens,1).cpu().tolist(),
                        generated_exact_positions_vs_native=int((torch.cat(tokens,1)==native_tokens).sum()),
                        local_dispatch_bytes_including_padding=dp,local_return_bytes=rt,local_count_exchange_bytes=ct,
                        local_peak_ledger_bytes=peak_state,
                        grouped_parity=bool(torch.equal(prefill_logits,grouped_ref)) if c=="fp32_residual" else None)
                per_rep.append(dict(slowest_rank_ms=float(t[0]),prefill_ms=float(t[1]),decode_step_ms=t[2:1+v.generate].tolist(),
                    slowest_rank_stages_ms=dict(zip(names,vals.tolist())),local_dispatch_bytes=dp,local_return_bytes=rt,
                    local_count_exchange_bytes=ct,local_peak_ledger_bytes=peak_state,
                    peak_torch_bytes_max_rank=int(t[-1]) if device.type=="cuda" else None))
            if bench:
                samples=per_rep[v.warmup:];wall=[s["slowest_rank_ms"] for s in samples];pre=[s["prefill_ms"] for s in samples]
                ds=[y for s in samples for y in s["decode_step_ms"]];B=world*v.batch_per_rank
                results[c]=dict(warmup=per_rep[:v.warmup],samples=samples,ttft_ms_p50=percentile(pre,.5),ttft_ms_p95=percentile(pre,.95),
                    itl_ms_p50=percentile(ds,.5),itl_ms_p95=percentile(ds,.95),request_ms_p50=percentile(wall,.5),request_ms_p95=percentile(wall,.95),
                    prefill_tokens_s=B*v.prompt*1000/percentile(pre,.5),decode_tokens_s=B*1000/percentile(ds,.5),
                    generated_tokens_s_end_to_end=B*v.generate*1000/percentile(wall,.5))
        status=torch.tensor(int(passed),device=device);dist.all_reduce(status,op=dist.ReduceOp.MIN)
        save_json(v.out/f"rank{rank}.json",dict(settings=stamp,passed=bool(status.item()),quality=quality,measurement=results,
            aggregate_token_counts_for_timing=world*v.batch_per_rank,scope="Complete live eager HF model, one request shard per rank, fixed-length greedy decode with KV cache."))
        if not status.item():raise RuntimeError("Uncompressed FP32-transport/grouped model parity failed")
    finally:dist.destroy_process_group()
if __name__=="__main__":main()

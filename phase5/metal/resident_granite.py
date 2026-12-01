"""Single-device Granite engineering observation: MPS model/KV cache and a host-staged Metal return codec."""
import argparse
import os
from contextlib import ExitStack
from collections import defaultdict
from pathlib import Path
from time import perf_counter
from types import MethodType
from unittest.mock import patch
import torch
from transformers import AutoTokenizer,GraniteMoeConfig,GraniteMoeForCausalLM
from model import HERE,P4,GRANITE_CACHE,ExtendedDevice,MetalState,State4,ARMS,granite_load,granite_weights,prediction_api,read,save,filehash
from granite_native import slots,no_codec

ARMS_TO_RUN=("native","no_codec","grouped_bf16","rotated2","shared32_single")
DEV_FILE=P4/"results/dev.json"

class MeasuredMetal:
    """Shared-memory buffer copies from/to the CPU API are separate from Torch MPS tensor copies."""
    def __init__(self,device):
        self.device=device
        self.buffers=device.buffers
        self.bytes=defaultdict(int)
    def buf(self,value):
        if not isinstance(value,int):self.bytes["host_to_Metal_shared_buffer"]+=value.nbytes
        return self.device.buf(value)
    def read(self,*args):
        result=self.device.read(*args);self.bytes["Metal_shared_buffer_to_host"]+=result.nbytes
        return result
    def release(self,keys):self.device.release(keys)
    def run(self,steps):return self.device.run(steps)

def remote_to_host(x,counters,kind):
    counters[kind]+=x.nbytes
    return x.detach().cpu()

def route_ids(order,counts,topk,T):
    e=torch.repeat_interleave(torch.arange(len(counts)),torch.tensor(counts))
    result=torch.empty_like(order)
    result[order]=e
    return result.reshape(T,topk)

class Execution:
    def __init__(self,net,name,codec_engine,dev,prompt_len,debug):
        self.net=net;self.name=name;self.engine=codec_engine;self.dev=dev;self.debug=debug
        self.counters=dev.bytes;self.route=[]
        mask=torch.ones(1,prompt_len,dtype=torch.bool)
        self.state=(None if name in ("native","no_codec") else
                    MetalState(dev,name,mask,"granite") if codec_engine=="metal" else State4(ARMS[name],mask))
    def block(self,b,h):
        # All weight-bearing MLP GEMMs and native BF16 gate multiplications execute on MPS.
        order,index,gates,counts,logits,y=slots(b,h)
        assert h.device.type==y.device.type==logits.device.type=="mps"
        width=h.shape[-1];T=len(logits);k=b.router.top_k
        o=remote_to_host(order,self.counters,"MPS_to_host_slot_order")
        gs=remote_to_host(gates,self.counters,"MPS_to_host_gate_weights")
        ys=remote_to_host(y,self.counters,"MPS_to_host_gate_weighted_expert_vectors")
        ids=route_ids(o,counts,k,T)
        weights=torch.empty_like(gs);weights[o]=gs
        weighted=torch.empty_like(ys);weighted[o]=ys
        st=self.state;st.record(weights.view(T,k),ids)
        if st.arm.prediction:
            st.h=remote_to_host(h.flatten(0,1),self.counters,"MPS_to_host_predictor_inputs")
        grouped=st.combine(weighted.view(T,k,width),ids,len(counts)).reshape_as(h)
        self.counters["host_to_MPS_combined_outputs"]+=grouped.nbytes
        return grouped.to("mps"),logits
    def execute(self,ids,cache=None):
        # The publisher router performs expert_size.tolist() for CPU expert segment sizes.
        # Count int64 values materialized by that implicit interface separately.
        self.counters["MPS_router_to_host_count_values_logical"]+=len(self.net.model.layers)*self.net.config.num_local_experts*8
        with ExitStack() as stack:
            if self.engine=="reference":
                stack.enter_context(patch.object(prediction_api,"weights",granite_weights))
            for layer in self.net.model.layers:
                b=layer.block_sparse_moe
                if self.name in ("native","no_codec"):
                    if self.debug:
                        def trace(mod,inputs,data):
                            order,_,_,counts,logits=data
                            self.route.append(route_ids(order.cpu(),counts,mod.top_k,len(logits)).byte())
                        stack.callback(b.router.register_forward_hook(trace).remove)
                    if self.name=="no_codec":stack.enter_context(patch.object(b,"forward",MethodType(no_codec,b)))
                else:
                    fn=lambda block,x:self.block(block,x)
                    stack.enter_context(patch.object(b,"forward",MethodType(fn,b)))
            return self.net(ids,past_key_values=cache,use_cache=True)

def trial(net,dev,name,engine,x,steps,debug=False):
    dev.bytes.clear();cache=None;ids=x;route=None;prefill=None;generated=[];times=[];wire=[];gpu_us=[]
    peak=torch.mps.current_allocated_memory();driver=torch.mps.driver_allocated_memory()
    torch.mps.synchronize();begin=perf_counter()
    for t in range(steps):
        start=perf_counter();ex=Execution(net,name,engine,dev,ids.shape[1],debug and t==0)
        try:
            o=ex.execute(ids,cache);cache=o.past_key_values
            ids=o.logits[:,-1].argmax(-1,keepdim=True)
            torch.mps.synchronize();times.append((perf_counter()-start)*1e3)
            peak=max(peak,torch.mps.current_allocated_memory());driver=max(driver,torch.mps.driver_allocated_memory())
            if debug and t==0:
                prefill=o.logits.detach().float().cpu()
                route=torch.stack(ex.route if ex.state is None else ex.state.ids)
            if engine=="metal" and ex.state is not None:
                gpu_us+=ex.state.path_us;wire+=ex.state.wire_records
            generated.append(ids)
        finally:
            if engine=="metal" and ex.state is not None:ex.state.close()
    torch.mps.synchronize();elapsed=(perf_counter()-begin)*1e3
    return dict(total_ms=elapsed,ttft_ms=times[0],itl_ms=times[1:],generated=torch.cat(generated,1).cpu().flatten().tolist(),
        explicit_copy_bytes=dict(dev.bytes),return_payload_bytes=sum(sum(l["returns"]) for l in wire),
        modeled_dispatch_bytes=sum(sum(l["dispatch"]) for l in wire),Metal_codec_device_us=sum(gpu_us),
        sampled_max_torch_mps_bytes=peak,sampled_max_driver_bytes=driver),prefill,route

def compare(logits,trace,base,route):
    z=logits-base
    return dict(max_abs=float(z.abs().max()),logit_rmse=float(z.double().square().mean().sqrt()),
                changed_top1=int((logits.argmax(-1)!=base.argmax(-1)).sum()),positions=logits.shape[1],
                changed_routes=int((trace.sort(-1).values!=route.sort(-1).values).any(-1).sum()),
                routing_decisions=trace.numel()//trace.shape[-1])

def percentile(v,q):return float(torch.tensor(v,dtype=torch.float64).quantile(q))

def small_model():
    # Tiny random expert MLP, vocabulary and layer count; the real Granite hidden width exercises all codecs.
    cfg=GraniteMoeConfig.from_pretrained(GRANITE_CACHE,local_files_only=True)
    cfg.num_hidden_layers=1;cfg.intermediate_size=8;cfg.vocab_size=64;cfg._attn_implementation="eager"
    torch.manual_seed(51053)
    return GraniteMoeForCausalLM(cfg).eval().to(torch.bfloat16),[dict(id="synthetic-operator-probe",ids=[5,9,3,21,18])]

@torch.inference_mode()
def run(v,report):
    if not torch.backends.mps.is_available():raise RuntimeError("MPS backend unavailable")
    if os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK","0") not in ("0",""):
        raise ValueError("Disable the Torch CPU operator fallback to diagnose actual device support")
    if v.job=="probe":net,docs=small_model()
    else:
        docs=read(DEV_FILE)["items"][:2];tok=AutoTokenizer.from_pretrained(GRANITE_CACHE,local_files_only=True)
        docs=[dict(id=d["id"],ids=tok(d["text"],add_special_tokens=False)["input_ids"][:v.prompt+1]) for d in docs]
        assert all(len(d["ids"])==v.prompt+1 for d in docs)
        net=granite_load()
    report["cpu_parameter_bytes"]=sum(p.nbytes for p in net.parameters())
    report["cpu_head_tied"]=net.get_input_embeddings().weight is net.get_output_embeddings().weight
    net.eval().requires_grad_(False).to("mps")
    report["bytes_immediately_after_transfer"]=sum(p.nbytes for p in net.parameters())
    report["head_tied_immediately_after_transfer"]=net.get_input_embeddings().weight is net.get_output_embeddings().weight
    if net.config.tie_word_embeddings:
        net.tie_weights()
        assert net.get_input_embeddings().weight is net.get_output_embeddings().weight
    report["head_tied_during_inference"]=net.get_input_embeddings().weight is net.get_output_embeddings().weight
    assert all(p.device.type=="mps" for p in net.parameters()) and all(b.device.type=="mps" for b in net.buffers())
    report["parameter_bytes"]=sum(p.nbytes for p in net.parameters());report["layers"]=len(net.model.layers)
    dev=MeasuredMetal(ExtendedDevice(["variants.metal","mean.metal"]))
    try:
        for d in docs:
            x=torch.tensor([d["ids"][:-1]],device="mps");target=torch.tensor(d["ids"][1:])
            q={};quality={};timed={}
            item=dict(document=d["id"],input_ids=x.cpu().flatten().tolist(),next_token_targets=target.tolist(),
                      numerical=q,diagnostic_single_run=quality,timing=timed)
            report["documents"].append(item)
            for name in ARMS_TO_RUN:
                engines=("reference","metal") if name in ARMS else ("mps",)
                for engine in engines:
                    key=f"{name}/{engine}"
                    record,logits,r=trial(net,dev,name,engine,x,v.generate,True)
                    if name=="native":base,base_ids=logits,r
                    q[key]=dict(vs_native=compare(logits,r,base,base_ids),
                        nll=float(torch.nn.functional.cross_entropy(logits[0].double(),target)),
                        correct=int((logits[0].argmax(-1)==target).sum()),generated=record["generated"])
                    quality[key]=record
                    if name=="no_codec" and (q[key]["vs_native"]["max_abs"] or q[key]["vs_native"]["changed_routes"]):
                        raise RuntimeError("Native/no-codec parity failed on the actual MPS model")
                    if engine=="reference":ref,ref_route=logits,r
                    if engine=="metal":
                        q[key]["vs_same_MPS_model_CPU_codec"]=compare(logits,r,ref,ref_route)
                        if name=="grouped_bf16" and (not torch.equal(logits,ref) or not torch.equal(r,ref_route)):
                            raise RuntimeError("Grouped BF16 MPS+Metal and MPS+CPU-reference discrepancy")
            save(v.output,report)
            if v.job=="run":
                for name in ARMS_TO_RUN:
                    engine="metal" if name in ARMS else "mps"
                    all_samples=[trial(net,dev,name,engine,x,v.generate)[0] for _ in range(v.warmup+v.reps)]
                    samp=all_samples[v.warmup:];total=[r["total_ms"] for r in samp]
                    pre=[r["ttft_ms"] for r in samp];itl=[i for r in samp for i in r["itl_ms"]]
                    timed[name]=dict(warmup=all_samples[:v.warmup],samples=samp,ttft_ms_p50=percentile(pre,.5),ttft_ms_p95=percentile(pre,.95),
                        itl_ms_p50=percentile(itl,.5),itl_ms_p95=percentile(itl,.95),end_to_end_ms_p50=percentile(total,.5),
                        end_to_end_ms_p95=percentile(total,.95),generated_tokens_per_second=v.generate*1000/percentile(total,.5))
                    save(v.output,report);print(d["id"],name,timed[name]["end_to_end_ms_p50"],flush=True)
        report["passed"]=True
    finally:dev.device.close()

def main():
    p=argparse.ArgumentParser();p.add_argument("job",choices=["probe","run"]);p.add_argument("--output",type=Path)
    p.add_argument("--prompt",type=int,default=12);p.add_argument("--generate",type=int,default=3)
    p.add_argument("--warmup",type=int,default=2);p.add_argument("--reps",type=int,default=7);v=p.parse_args()
    assert v.prompt>=2 and v.generate>=2 and min(v.warmup,v.reps)>=1
    v.output=v.output or HERE/("resident-granite-"+v.job+".json")
    gate=HERE/"resident-granite-probe.json";digest=filehash(Path(__file__))
    kernel_sources={n:filehash(HERE/n) for n in ("model.py","cases.py","backend.py","runtime.mm","codec.metal")}
    if v.job=="run":
        prior=read(gate);assert prior["passed"] and prior["implementation_sha256"]==digest and prior["codec_source_sha256"]==kernel_sources
    report=dict(job=v.job,passed=False,torch=torch.__version__,device="MPS model, custom Metal return kernels",
        implementation_sha256=digest,codec_source_sha256=kernel_sources,dev_manifest=filehash(DEV_FILE),
        checkpoint_manifest_sha256=filehash(P4/"granite_results/checkpoint.json"),documents=[],
        measurement="Synchronized host intervals include PyTorch MPS, CPU orchestration, tensor transfers, separate Metal command queue and greedy selection. Byte counters describe tensor/API copies in unified memory. Memory snapshots are lower bounds on peaks.",scope=(
        "Synthetic one-layer operator/bridge probe. No timing or quality claims." if v.job=="probe" else
        "One M4, real pretrained Granite on MPS, two reused development prompts, synchronized fixed-length greedy decode. Explicit CPU staging, no physical network."))
    try:run(v,report)
    except Exception as e:
        report["failure"]=f"{type(e).__name__}: {e}"
        save(v.output,report)
        raise
    save(v.output,report);print(v.job,"passed",v.output,flush=True)
if __name__=="__main__":main()

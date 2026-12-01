"""CPU lifecycle model for the exact synchronous vLLM adapter call signatures.

Uses mock collectives. The mathematical oracle on captured tensors is adapter_test.py.
"""
import importlib.util
import json
from pathlib import Path
import sys
from types import ModuleType,SimpleNamespace

import torch
from grouped import Adapter
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]

def load_wrapper():
    if "vllm" in sys.modules:raise ValueError("Run this isolated mock test in a fresh interpreter")
    sys.path.insert(0,str(HERE))
    calls={}
    class Modular:
        is_sequence_parallel=False
        def supports_async(self):return False
        def prepare(self,a1,weights,ids,*args):
            return calls["x"].clone(),None,None,calls["ids"].clone(),calls["gates"].clone()
    class Worker:pass
    def module(path,attrs):
        ns=ModuleType(path);vars(ns).update(attrs);sys.modules[path]=ns
    module("vllm.distributed",{f"get_{g}_group":lambda name=g:calls[name] for g in ("dp","ep","tp")})
    module("vllm.forward_context",dict(get_forward_context=lambda:calls["context"]))
    head="vllm.model_executor.layers.fused_moe."
    module(head+"routed_experts",dict(RoutedExperts=object))
    module(head+"prepare_finalize.naive_dp_ep",dict(MoEPrepareAndFinalizeNaiveDPEPModular=Modular))
    module(head+"topk_weight_and_reduce",dict(TopKWeightAndReduceContiguous=object,TopKWeightAndReduceDelegate=type("Delegate",(),{})))
    module("vllm.v1.worker.gpu_worker",dict(Worker=Worker))
    spec=importlib.util.spec_from_file_location("rect8_test_worker",HERE/"grouped_worker.py");worker=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)
    return worker,calls,Modular

def main():
    w,sim,M=load_wrapper();sizes=[2,1,2,0,1,2,1,1]
    sorted_home=torch.repeat_interleave(torch.arange(8),torch.tensor(sizes))
    total=len(sorted_home);rng=torch.Generator().manual_seed(82338)
    selection=json.loads((ROOT/"phase8/design/metal-final.json").read_bytes())
    rows=[]
    for m in ("olmoe","granite"):
        schedule=selection[m]["finalist"];l=next(i for i,s in enumerate(schedule) if s["pred"]=="route") if m=="olmoe" else next(i for i,s in enumerate(schedule) if s["return"]=="fit4")
        a=Adapter(m,"finalist",ROOT,l);d=a.width;E=a.experts
        ids=torch.stack([torch.randperm(E,generator=rng)[:8] for _ in range(total)])
        gates=torch.rand((total,8),generator=rng).softmax(-1).bfloat16()
        hidden=torch.randn((total,d),generator=rng).bfloat16()
        raw=[torch.randn((total,d),generator=rng).bfloat16() for _ in range(8)]
        for rank in range(8):
            present=(ids//(E//8)==rank).any(1)
            raw[rank][~present]=0
        qs=[a.encode_return(raw[i],ids,gates,sorted_home,i) for i in range(8)]
        restored_all=sum(a.combine(raw[i],ids,gates,sorted_home,i) for i in range(8))
        maxerr=0.
        for rank in range(8):
            mine=sorted_home==rank
            def combine(q,is_sequence_parallel):
                assert not is_sequence_parallel and torch.equal(q,qs[rank])
                return sum(qs)[mine].clone()
            grp=SimpleNamespace(world_size=8,rank_in_group=rank,combine=combine)
            sim.update(dp=grp,ep=grp,tp=SimpleNamespace(world_size=1),context=SimpleNamespace(dp_metadata=SimpleNamespace(
                       get_chunk_sizes_across_dp_rank=lambda:sizes)),x=hidden,gates=gates,ids=ids)
            prep=M();module=SimpleNamespace(quant_method=SimpleNamespace(moe_kernel=SimpleNamespace(prepare_finalize=prep)))
            expert_map=torch.full((E,),-1,dtype=torch.long);expert_map[rank*(E//8):(rank+1)*(E//8)]=torch.arange(E//8)
            def original(x,g,ei):
                dx,_,_,global_ids,global_gates=prep.prepare(x,g,ei,E,expert_map,False,SimpleNamespace(quant_dtype=None))
                assert torch.equal(dx,a.dispatch(hidden,sorted_home,rank))
                out=torch.empty((len(x),d),dtype=torch.bfloat16)
                reducer=SimpleNamespace(apply=lambda output,fused_expert_output,**kwargs:fused_expert_output)
                prep.finalize(out,raw[rank],global_gates,global_ids,False,reducer)
                return out
            module.forward_modular=original;w.wrap(module,a)
            out=module.forward_modular(hidden[mine],gates[mine],ids[mine])
            ref=restored_all[mine].bfloat16()
            if len(out):
                err=(ref.float()-out.float()).abs()
                ulp=ref.abs().nextafter(torch.full_like(ref,float("inf"))).float()-ref.abs().float()
                assert (err<=ulp.clamp_min(3e-7)).all()
                maxerr=max(maxerr,float(err.max()))
            try:module.forward_monolithic()
            except RuntimeError:pass
            else:raise AssertionError("Monolithic path was accepted")
        rows.append(dict(model=m,layer=l,total_global_rows=total,physical_rank_simulations=8,
                         empty_source_rank_exercised=True,max_BF16_difference=maxerr))
    print(json.dumps({"scope":"CPU mock prepare/finalize + synthetic collectives","real_vllm_runs":0,"rows":rows},indent=2))
if __name__=="__main__":main()

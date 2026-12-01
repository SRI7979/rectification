"""Measure installation, storage reuse, synchronization and a controlled parameter streaming reference."""
import random
from pathlib import Path
from time import perf_counter
import torch
from device import *
from timer import timed

SOURCE="""
#include <metal_stdlib>
using namespace metal;
kernel void update6(device int* x,uint i[[thread_position_in_grid]]){x[i]=3*x[i]+5;}
kernel void stream6(device const ushort* w,device float* partial,uint g[[threadgroup_position_in_grid]],
                    uint i[[thread_index_in_threadgroup]]){
    float x=as_type<float>(uint(w[g*32+i])<<16);float sum=simd_sum(x);
    if(i==0)partial[g]=sum;
}
"""
def sync_host(fn):
    torch.mps.synchronize();s=perf_counter();fn();torch.mps.synchronize();return (perf_counter()-s)*1e6
def main():
    torch.set_num_threads(1);lib=torch.mps.compile_shader(SOURCE);probe=torch.arange(35,dtype=torch.int32,device='mps')*2
    alias=probe[2:34];ptr=alias.untyped_storage().data_ptr();lib.update6(alias,threads=32,group_size=32);observed=(probe+1).cpu()
    expected=torch.arange(35,dtype=torch.int32)*2;expected[2:34]=expected[2:34]*3+5
    assert torch.equal(observed,expected+1) and ptr==probe.untyped_storage().data_ptr()
    out=dict(torch=torch.__version__,warmups=5,repeats=31,storage_offset_elements=alias.storage_offset(),same_mps_storage=True,
             writes_visible_to_following_torch_op=True,previous_torch_op_observed=True,outside_view_unchanged=True,models={})
    for model in ('granite','olmoe'):
        ws=model_weights(model,5);source=torch.cat([ws[k].flatten() for k in ('V','C','U','b')]).contiguous()
        flat=source.to('mps');pt=torch.empty(len(source)//32,dtype=torch.float32,device='mps')
        base=BufferSet(96,1024 if model=='granite' else 2048,'shared32_single',[5]);pointers=[x.data_ptr() for x in base.bufs.values()]
        base.bufs['mem'].fill_(42);base.bufs['sc'].fill_(2);base.reset()
        assert not base.bufs['mem'].cpu().any() and not base.bufs['sc'].cpu().any() and pointers==[x.data_ptr() for x in base.bufs.values()]
        empty=lambda:None
        def install():flat.copy_(source,non_blocking=True)
        def allocate():torch.empty_like(flat)
        def stream():lib.stream6(flat,pt,threads=len(source),group_size=32)
        def gpu_copy():flat.copy_(gpu_src)
        gpu_src=flat.clone();funcs=dict(sync_only=empty,allocator_recycled=allocate,host_to_reused_mps=install,gpu_to_reused_mps=gpu_copy,
                                       parameter_scan=stream,q8_reset=base.reset)
        order=[];by={n:[] for n in funcs};rng=random.Random(661004)
        for j in range(36):
            ns=list(funcs);rng.shuffle(ns)
            if j>=5:order.append(ns)
            for n in ns:
                z=timed(funcs[n]) if n not in ('sync_only','allocator_recycled') else (None,sync_host(funcs[n]))
                if j>=5:by[n].append(z)
        ref=source.float().reshape(-1,32).sum(1);err=(ref-pt.cpu()).abs().max().item()
        assert torch.allclose(ref,pt.cpu(),rtol=1e-5,atol=1e-5)
        out['models'][model]=dict(weight_layer_B=flat.nbytes,full_replica_B=flat.nbytes*(16 if model=='olmoe' else 24),
            physical_read_count_scope='stream6 issues one load per parameter element; cache/DRAM transactions unavailable',
            stream_partial_max_abs=err,state_zero_after_reset=True,same_pool_storage_after_reset=True,
            timings={n:dict(host_us=stats([x[1] for x in arr]),device_us=(stats([x[0] for x in arr]) if arr[0][0] is not None else None)) for n,arr in by.items()},orders=order)
    (HERE/'results/attribution.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()

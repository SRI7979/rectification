"""Single physical CUDA GPU microbenchmarks; device events and measured Torch allocator peaks."""
from pathlib import Path
import argparse
import json
import random
import sys
import torch
from safetensors.torch import load_file
from cuda_codec import CudaCodec,SPECS,SOURCE,HERE
sys.path.insert(0,str(HERE/"dist"))
from shared import file_sha,save_json,weight_path,prediction
from dist_runner import percentile

def event():
    e=torch.cuda.Event(enable_timing=True);e.record();return e

def bench(fn,warm,reps,name):
    times=[];peaks=[]
    for i in range(warm+reps):
        torch.cuda.synchronize();init=torch.cuda.memory_allocated();torch.cuda.reset_peak_memory_stats()
        with torch.cuda.nvtx.range(name):
            start=event();result=fn();end=event();end.synchronize()
        times.append(start.elapsed_time(end)*1000)
        peaks.append(torch.cuda.max_memory_allocated()-init);del result
    return dict(us_p50=percentile(times[warm:],.5),us_p95=percentile(times[warm:],.95),
                first_us=times[0],warmed_samples_us=times[warm:],peak_torch_incremental_bytes=max(peaks))

@torch.inference_mode()
def main():
    a=argparse.ArgumentParser();a.add_argument("--gate",required=True,type=Path);a.add_argument("--output",required=True,type=Path)
    a.add_argument("--width",type=int,nargs="+",default=[1024,2048]);a.add_argument("--messages",type=int,nargs="+",default=[1,8,32,96,256,1024])
    a.add_argument("--candidate",nargs="+",choices=SPECS,default=list(SPECS));a.add_argument("--warmup",type=int,default=10);a.add_argument("--reps",type=int,default=40)
    a.add_argument("--decompose",action="store_true",help="Time unfused diagnostic PyTorch primitives separately from the optimized kernels")
    v=a.parse_args();assert v.warmup>=1 and v.reps>=1
    if not torch.cuda.is_available():raise SystemExit("This benchmark requires a physical NVIDIA GPU")
    gate=json.loads(v.gate.read_text())
    assert gate["passed"] and gate["device"]=="cuda" and gate["hardware"]==torch.cuda.get_device_name()
    assert gate["torch"]==torch.__version__ and file_sha(SOURCE)==gate["kernel_sha256"]
    torch.cuda.manual_seed_all(20261129);torch.backends.cuda.matmul.allow_tf32=False
    dev=torch.device("cuda",torch.cuda.current_device());out=[]
    for d in v.width:
        if d not in (1024,2048) and any(SPECS[n].predictive for n in v.candidate):
            raise ValueError("Predictor weights are only calibrated at H=1024 and 2048; choose ordinary/temporal for synthetic widths")
        model={1024:"granite",2048:"olmoe"}.get(d,"synthetic")
        p=load_file(str(weight_path(model,0)),device=str(dev)) if model!="synthetic" else None
        for m in v.messages:
            if m<1:raise ValueError("At least one message required")
            h=torch.randn(m,d,device=dev).bfloat16();y=torch.randn_like(h)
            # Controlled synthetic workload: 2 active owned experts per remote token, 1 remote sender per home.
            # Shapes/weights, software and wire format are real. Dense and skewed top-k are measured by dist_runner.
            tokens=torch.arange(m,device=dev,dtype=torch.int32);send=(tokens+1)%8
            slots=torch.arange(m,device=dev,dtype=torch.int32)
            pix=torch.full((m,8),-1,device=dev,dtype=torch.int32);pix[slots.long(),send.long()]=slots
            local=torch.randn_like(y);e=torch.zeros((m,8),device=dev,dtype=torch.long)
            experts=p["b"].shape[0] if p else 64
            e[:,0]=send*(experts//8);e[:,1]=e[:,0]+1
            g=h.new_zeros((m,8));g[:,0]=.33;g[:,1]=.22
            pred=prediction(h,e,g,p) if p else None
            arms=list(v.candidate);random.Random(111+m+d).shuffle(arms)
            for name in arms:
                codec=CudaCodec(name,d,8,dev);state=codec.state(m)
                pp=pred if SPECS[name].predictive else None
                def encode(local_copy=False):
                    return codec.encode(y,tokens,send,3,state=state,slots=slots,prediction=pp,return_local=local_copy)
                state.reset();wire=encode();torch.cuda.synchronize()
                ops=dict(encode_pack_feedback=encode,decode_predict_add=lambda:codec.decode(wire,prediction=pp),
                         decode_predict_add_combine=lambda:codec.combine(wire,pix,local,prediction=pp),
                         encode_with_residual_export=lambda:encode(True))
                if pp is not None:
                    ops["one_endpoint_predict"]=lambda:prediction(h,e,g,p)
                    ops["standalone_prediction_subtract"]=lambda:y.float()-pp
                    def roundtrip():
                        sp=prediction(h,e,g,p);w=codec.encode(y,tokens,send,3,state=state,slots=slots,prediction=sp)
                        hp=prediction(h,e,g,p);return codec.combine(w,pix,local,prediction=hp)
                else:
                    def roundtrip():return codec.combine(encode(),pix,local)
                ops["both_endpoints_no_network"]=roundtrip
                if name=="grouped_bf16":ops["contiguous_bf16_copy"]=lambda:y.clone()
                if v.decompose:
                    # Diagnostic kernels measure explicit materialization costs. Their times do not sum
                    # to fused time: fusion changes traffic, dispatch count and reduction order.
                    from offset import fit
                    sig=y.float() if pp is None else y.float()-pp
                    bits=3 if codec.spec.family==3 else 2
                    if codec.spec.family:
                        codes=torch.randint(0,1<<bits,(m,d),device=dev,dtype=torch.int32)
                        lanes=8 if bits==3 else 4
                        sh=torch.arange(lanes,device=dev,dtype=torch.int32)*bits
                        def packing():
                            words=(codes.reshape(m,-1,lanes)<<sh).sum(-1,dtype=torch.int32)
                            if bits==2:return words.byte()
                            return torch.stack([words.byte(),(words>>8).byte(),(words>>16).byte()],-1).flatten(1)
                        ops["standalone_pack_codes"]=packing
                    if codec.spec.family==1:
                        ops["standalone_fitted_parameters_assign"]=lambda:fit(sig.reshape(m,-1,32),2)
                    if state.arrays:
                        # Materialized q8 group-of-64 state, matching nearest-even and transmitted half scales.
                        def materialize(i):
                            q,sc=state.arrays[2*i:2*i+2]
                            return (q.reshape(m,-1,64).float()*sc[:,:,None].float()).reshape(m,d)
                        def feedback():
                            prior=materialize(0)
                            if codec.spec.banks==2: prior=.35*prior+.65*materialize(1)
                            return sig+codec.gain*prior
                        def commit():
                            for i in range(codec.spec.banks):
                                beta=(.7,.3)[i] if codec.spec.banks==2 else codec.spec.beta
                                value=(beta*materialize(i)+(1-beta)*sig).reshape(m,-1,64)
                                sc=(value.abs().amax(-1)/127).half()
                                q=(value/sc.masked_fill(sc==0,1).float()[:,:,None]).round().clamp(-127,127).to(torch.int8)
                                state.arrays[2*i].copy_(q.reshape(m,d));state.arrays[2*i+1].copy_(sc)
                        ops["standalone_q8_reconstruct_feedback"]=feedback
                        ops["standalone_q8_history_commit"]=commit
                    residual=codec.decode(wire,prediction=torch.zeros_like(pp) if pp is not None else None)
                    if pp is not None:ops["standalone_prediction_add"]=lambda:pp+residual
                    ops["standalone_one_remote_one_local_combine"]=lambda:(local.float()+residual).bfloat16()
                rec={k:bench(f,v.warmup,v.reps,name+"/"+k) for k,f in ops.items()}
                for k in ("encode_pack_feedback","decode_predict_add_combine","both_endpoints_no_network"):
                    rec[k]["packet_GB_per_s"]=m*codec.packet_bytes/(1e3*rec[k]["us_p50"])
                out.append(dict(arm=name,width=d,messages=m,shape_from=model,packet_bytes=codec.packet_bytes,
                    persistent_q8_bytes=state.nbytes,predictor_bytes_per_layer=sum(x.nbytes for x in p.values()) if pp is not None else 0,
                    measurements=rec));print(name,d,m,flush=True)
            save_json(v.output,dict(hardware=gate["hardware"],torch=torch.__version__,cuda=torch.version.cuda,
                kernel_sha256=file_sha(SOURCE),gate_sha256=file_sha(v.gate),
                scope="Synthetic activations, real packet layout and shared32 weights. Isolated device event intervals; comparisons include dispatch overhead between GPU operations.",
                results=out))
if __name__=="__main__":main()

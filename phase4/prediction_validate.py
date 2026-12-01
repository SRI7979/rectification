"""Check isolated dispatch endpoints on BF16/FP8, real experts and frozen physical returns."""
from contextlib import ExitStack
import json
import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from prediction_capture import RESULT,CACHE,save
from prediction_fit import load,paths,WIRE,encode
from prediction_api import endpoints,dispatch_buckets
from prediction import dispatch_wire,dispatch_read

def raw_experts(h,experts,layer):
    wm=json.loads((CACHE/"model.safetensors.index.json").read_text())["weight_map"]
    raw=torch.empty(*experts.shape,h.shape[1],dtype=torch.bfloat16)
    with ExitStack() as stack:
        files={}
        def weight(name):
            shard=wm[name]
            if shard not in files:files[shard]=stack.enter_context(safe_open(str(CACHE/shard),framework="pt",device="cpu"))
            return files[shard].get_tensor(name)
        for e in experts.unique().tolist():
            i,j=torch.where(experts==e)
            base=f"model.layers.{layer}.mlp.experts.{e}."
            raw[i,j]=F.linear(F.silu(F.linear(h[i],weight(base+"gate_proj.weight")))*F.linear(h[i],weight(base+"up_proj.weight")),weight(base+"down_proj.weight"))
    return raw

@torch.inference_mode()
def validate():
    torch.set_num_threads(1);out=[]
    for layer in (3,8,15):
        t=load("dev",layer)
        for k in list(t):t[k]=t[k][:8]
        h=t["h"];e=t["experts"].long();g=t["gates"]
        rows,send,y=paths(t);keys=rows*8+send
        assert torch.equal(t["rows"].long(),torch.arange(len(h)))
        for fmt in ("bf16","e5m2"):
            x=h.clone() if fmt=="bf16" else h.float().to(torch.float8_e5m2).bfloat16()
            reconstructed=raw_experts(x,e,layer)
            row_diff=(reconstructed.float()-t["raw"].float()).abs().max().item()
            if fmt=="bf16":assert torch.equal(reconstructed,t["raw"])
            tg=dict(t,raw=reconstructed)
            _,_,target=paths(tg);records=0;graphbytes=0;gatebytes=0
            for use,home,remote,bytesbuf in dispatch_buckets(h,g,e,keys,8,64,layer,fmt):
                for a,b in zip(home,remote):assert torch.equal(a,b) and a.data_ptr()!=b.data_ptr()
                # Independent scalar parser / packer on every sampled row.
                for j,ix in enumerate(use.tolist()):
                    slot=e[rows[ix]]//8==send[ix]
                    ref=dispatch_wire(h[rows[ix]],e[rows[ix],slot],g[rows[ix],slot],int(rows[ix]),int(send[ix]),layer,fmt)
                    assert ref==bytesbuf[j].tobytes()
                    qh,qe,qg,_=dispatch_read(ref)
                    assert torch.equal(qh,x[rows[ix]]) and torch.equal(qg,g[rows[ix],slot])
                    assert torch.equal(qe,e[rows[ix],slot])
                graphbytes+=bytesbuf.nbytes;gatebytes+=2*remote[1].numel();records+=len(use)
            for name in ("mean","shared32"):
                ps,pr=endpoints(name,layer,h,g,e,keys,8,64,fmt)
                assert torch.equal(ps,pr)
                # Restore grouped BF16 values via physical FP32 residual bytes, then combine.
                fwire=(target-ps).contiguous().numpy().astype("<f4").tobytes()
                q=torch.from_numpy(np.frombuffer(fwire,dtype="<f4").copy()).reshape_as(target)+pr
                cast_equal=torch.equal(target.bfloat16(),q.bfloat16())
                bound=torch.finfo(torch.float32).eps*4*(ps.abs()+target.abs()+1e-30)
                assert torch.all((target-q).abs()<=bound)
                def combine(y):
                    return torch.zeros(len(h),h.shape[1]).index_add_(0,rows,y).bfloat16()
                base_sum=combine(target);restored=combine(q)
                sum_abs=torch.zeros(len(h),h.shape[1]).index_add_(0,rows,target.abs()+ps.abs())
                diff=(base_sum.float()-restored.float()).abs()
                # Float subtract/add plus the two independent BF16 roundings, including ties.
                assert torch.all(diff <= (.008+16*torch.finfo(torch.float32).eps)*sum_abs+1e-30)
                recast=combine(q.bfloat16().float())
                exact64=((target.double()-ps.double())+pr.double()).bfloat16().float()
                assert torch.equal(combine(exact64),base_sum)
                u=target-ps;qr=encode(u,rows,send,layer);e0=pr+qr-target
                # A token-only call gets identical message information and can run independently.
                others=(rows==3)
                target_s,home_s=endpoints(name,layer,h,g,e,keys[others],8,64,fmt)
                isolated=(target_s-ps[others]).abs().max().item()
                assert torch.allclose(target_s,ps[others],atol=1e-4,rtol=2.e-5)
                mismatch={}
                for what,z in [("home_bf16",pr.bfloat16().float()),("home_scale_1.02",pr*1.02)]:
                    new=z+qr-target
                    mismatch[what]=dict(relative_return_sse=float(new.square().sum()/e0.square().sum()),
                                        endpoint_rmse=float((z-ps).square().mean().sqrt()))
                out.append(dict(layer=layer,dispatch=fmt,predictor=name,tokens=len(x),remote_messages=records,dispatch_bytes=graphbytes,
                                gate_bytes=gatebytes,actual_raw_expert_max_difference_from_bf16=row_diff,endpoint_exact=True,
                                fp32_residual_max_error=(q-target).abs().max().item(),individual_bf16_equal=cast_equal,
                                combined_bf16_equal=torch.equal(restored,base_sum),combined_max_abs=diff.max().item(),
                                combined_rmse=diff.square().mean().sqrt().item(),recast_combined_equal=torch.equal(recast,base_sum),
                                float64_control_exact=True,isolated_token_max_difference=isolated,disagreement=mismatch,
                                quantized_rmse=e0.square().mean().sqrt().item()))
    save(RESULT/"endpoint_checks.json",out)
    print(len(out),"matched endpoint and FP32 restoration checks passed")
if __name__=="__main__":validate()

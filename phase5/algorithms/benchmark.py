"""Microbenchmarks and protocol checks on real development messages. Local one-thread CPU."""
from time import perf_counter_ns
import numpy as np
import torch
from base import OUT,save
from fit import weightpath
from screen import pairs
from predict import weights,raw_quant,mode,endpoints,flagview,send_packet,receive
from wire4 import decode4,encode4
from study4 import fitted

def timed(fn,iters=31):
    for _ in range(3):fn()
    samples=[]
    for _ in range(iters):
        t=perf_counter_ns();fn();samples.append((perf_counter_ns()-t)/1e3)
    return dict(warmup=3,repeats=iters,median_us=float(np.median(samples)),p95_us=float(np.quantile(samples,.95)))
def selected_packet(y,p,rows,s,layer):
    # Fair double encoder: keep the winning encoding, do not pay a third encode.
    direct,qd=raw_quant(y,rows,s,layer)
    resid,qr=raw_quant(y-p,rows,s,layer)
    bypass=((qd-y).square().sum(1)<(p+qr-y).square().sum(1)).numpy()
    resid[bypass]=direct[bypass];resid[bypass,14]=4
    return resid
def checked(layer,y,p,rows,s):
    alpha=torch.tensor([0.,.5,1.]).repeat((len(y)+2)//3)[:len(y)]
    buf,innov=send_packet(y,p,alpha,0.,rows,s,layer)
    assert set(flagview(buf).tolist())<=set([0,4,8])
    chosen=alpha[:,None]*p;baseline,decoded=raw_quant(y-chosen,rows,s,layer)
    restored=receive(buf,p,layer,rows,s)
    reverse=torch.arange(len(p)-1,-1,-1)
    assert torch.equal(receive(buf[reverse.numpy()],p[reverse],layer,rows[reverse],s[reverse]),restored[reverse])
    try:receive(buf,p,layer,rows+1,s)
    except ValueError:pass
    else:raise AssertionError("wrong endpoint successfully decoded")
    assert torch.equal(restored,decoded+chosen) and torch.equal(innov,(y-chosen)-decoded)
    zero=buf.copy();zero[:,14]=0;assert np.array_equal(zero,baseline)
    corrupt=buf.copy();corrupt[0,14]=12
    try:receive(corrupt,p,layer)
    except ValueError:pass
    else:raise AssertionError("unknown combined flag accepted")
    return dict(bytes_per_packet=buf.shape[1],flags=sorted(set(flagview(buf).tolist())),max_disagreement=0.)
def observations(model,layer):
    t,r,s,y=pairs(model,"dev",layer);row=t["rows"][r].long()
    # Restrict to consecutive real tokens from the first capture. Preserving original
    # compact indices avoids scheduling phantom token projections for the reuse test.
    ix=t["rows"].long()
    # The first 96 consecutive messages do not cross a document boundary.
    valid=torch.arange(min(96,len(y)));tidx=r[valid].unique();loc=ix[tidx];maxrow=int(loc.max())+1
    assert torch.equal(loc,torch.arange(maxrow)) and len(t["document"][tidx].unique())==1
    def scatter(v):
        dest=torch.zeros(maxrow,*v.shape[1:],dtype=v.dtype);dest[loc]=v[tidx];return dest
    h,g,ids=(scatter(t[k]) for k in ("h","gates","experts"));nexperts=64 if model=="olmoe" else 32
    results=[]
    for batch in [1,8,96]:
        k=ix[r[:batch]]*8+s[:batch];out=y[:batch];rows=k//8;send=k%8
        hsub=h[:int(rows.max())+1];gsub=g[:len(hsub)];isub=ids[:len(hsub)]
        models={}
        for name in ["mean","shared8","shared16","shared32","int8","latent"]:
            def end(reuse=False):return endpoints(model,name,layer,hsub,gsub,isub,k,8,nexperts,reuse)
            p,q=end();assert torch.equal(p,q)
            if name=="shared32":
                sp,rp=end(True);gap=(sp-rp).abs()
                # A changed GEMM batching shape can change FP32 mantissas on this CPU.
                reus=dict(max=float(gap.max()),different=int((gap!=0).sum()),sse=float(gap.square().sum()),timing=timed(lambda:end(True),11))
            else:reus=None
            models[name]=dict(two_endpoints=timed(end,11),max_endpoint_error=float((p-q).abs().max()),reuse=reus)
        p,_=endpoints(model,"shared32",layer,hsub,gsub,isub,k,8,nexperts)
        mode_times={x:timed(lambda x=x:mode(x,out,p,rows,send,layer)) for x in ["energy","partial","range","sample","oracle"]}
        def adaptive():
            alpha=mode("energy",out,p,rows,send,layer);buf=encode4(out-p*alpha[:,None],fitted,rows,send,layer)
            buf[:,14]=(4*(alpha==0)).numpy();return buf
        direct=timed(lambda:encode4(out,fitted,rows,send,layer))
        ordinary_round=timed(lambda:raw_quant(out,rows,send,layer))
        dual=timed(lambda:selected_packet(out,p,rows,send,layer));enc=timed(adaptive)
        selected=selected_packet(out,p,rows,send,layer);om=mode("oracle",out,p,rows,send,layer)
        # Equivalent minimum physical SSE decision except exact ties/FP32 difference metric.
        oq=receive(selected,p,layer);qb=decode4(encode4(out,fitted,rows,send,layer),fitted,out.shape[1],layer)
        assert ((oq-out).square().sum(1)<=(qb-out).square().sum(1)+1e-10).all()
        _,phys=raw_quant(out,rows,send,layer)
        recur=weights(model,"int8",layer);orig=weights(model,"shared32",layer)
        ss=sum(float((recur[key].float()-orig[key].float()).square().sum()) for key in ["U","V","C","b"])
        ww=sum(float(orig[key].float().square().sum()) for key in ["U","V","C","b"])
        slots=int((isub[rows].long()//(nexperts//8)==send[:,None]).sum())
        results.append(dict(batch=batch,parameters_relative_l2=(ss/ww)**.5,unique_tokens=len(rows.unique()),slots=slots,
             flags=checked(layer,out,p,rows,send),decision=mode_times,ordinary_encode=direct,ordinary_roundtrip=ordinary_round,
             energy_plus_encode=enc,minimum_of_two_sse_encodes=dual,endpoints=models))
    return results
@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    result={m:{str(l):observations(m,l) for l in layers} for m,layers in [("olmoe",[3,15]),("granite",[5,23])]}
    save(OUT/"benchmark.json",dict(threads=1,unit="microseconds (wall clock), no network",timings_under_concurrent_model_load=True,
                                  results=result))
if __name__=="__main__":main()

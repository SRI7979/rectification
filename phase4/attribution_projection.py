"""Decompose the held-development scalar bias that the frozen LUT can represent."""
from time import perf_counter
import torch
from attribution_bias import groups,ARMS,OUT,encode_info,accumulate
from common import read,save
@torch.inference_mode()
def run():
    torch.set_num_threads(1);start=perf_counter()
    table=torch.load(OUT/"decoder.pt",weights_only=True)
    trace=read(OUT/"bias_trace.json")["measures"]
    summaries={}
    for kind in ("code_layer","code_layer_offset"):
        k=4 if kind=="code_layer" else 16
        sums={n:torch.zeros(16,2,k,dtype=torch.float64) for n in ARMS}
        for _,l,y,rows,send,_,_,_,_ in groups("dev"):
            for name in ARMS:
                _,c,s,_,ob,err=encode_info(name,y,rows,send,l)
                accumulate(sums[name][l],c if k==4 else c+4*ob,s,err)
        summaries[kind]={}
        for n,t in sums.items():
            num,den=t[:,0,:],t[:,1,:]
            b=table["all_coefficients" if k==4 else "conditional_offset"][n].double()
            used=den>0
            before=(num[used].square()/den[used]).sum().item()
            after=((num-b*den)[used].square()/den[used]).sum().item()
            old=trace[n+"/plain"]["direct_sse"]
            new=trace[n+("/conditional" if k==4 else "/conditional_offset")]["direct_sse"]
            # For rotated vectors, wire projection sum vs model-space SSE has tiny
            # FP32 Hadamard rounding terms.
            assert abs((before-after)-(old-new))<1e-4*old
            summaries[kind][n]=dict(projectable_fraction_of_ordinary_error=before/old,
                projected_bias_removed_fraction=1-after/before,
                remaining_bias_fraction_of_ordinary_error=after/old,
                realized_direct_mse_improvement=1-new/old)
    save(OUT/"bias_projection.json",dict(seconds=perf_counter()-start,results=summaries))
if __name__=="__main__":run()

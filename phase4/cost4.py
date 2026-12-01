"""Controlled CPU timing, physical precision and parametric bandwidth/compute accounting."""
from dataclasses import asdict
from pathlib import Path
import statistics
import torch
import numpy as np
from environment4 import HERE4,RESULT,P3,save,read
from study4 import fitted,rotated,cheap,wide,cr
from wire4 import encode4,decode4,parts4
from efficiency import bench,messages
from safetensors.torch import load_file

def get_messages():
    from prediction_capture import TRACE
    result=[]
    for p in sorted((TRACE/"dev").glob("batch*/*.safetensors")):
        d=load_file(str(p));ids=d["experts"].long();h=d["raw"].shape[-1]
        vals=(d["raw"]*d["gates"][:,:,None]).float();rows=d["rows"].long()
        act,inv=(rows[:,None]*8+ids//8).flatten().unique(sorted=True,return_inverse=True)
        arr=torch.zeros(len(act),h).index_add_(0,inv,vals.flatten(0,1)).bfloat16().float()
        remote=arr[act%8!=act//8%8]
        result.append(remote[::max(1,len(remote)//128)][:128])
    if not result:raise ValueError("Development captures required")
    return result
def main():
    torch.set_num_threads(1);xs=get_messages()
    records=[]
    for a in (fitted,rotated,*cheap,wide):
        err=den=0.
        for layer,ys in enumerate(xs):
            k=torch.arange(len(ys))
            packet=encode4(ys,a,k,(k+1)%8,layer%16)
            q=decode4(packet,a,2048,layer%16);err+=float((ys-q).double().square().sum());den+=float(ys.double().square().sum())
        for n in (1,96):
            x=xs[len(xs)//2][:n];idx=torch.arange(n)
            wire=encode4(x,a,idx,(idx+1)%8,8)
            funcs={"encode":lambda:encode4(x,a,idx,(idx+1)%8,8),"decode":lambda:decode4(wire,a,2048,8)}
            perf=bench(funcs,17)
            # Logical passes when no full vector fits scratch. Operators fused within a pass.
            passes={"offset":3,"minmax":2,"lloyd":3 if a.fit=="ls" else 2,"sym":2}[a.codec]
            # Simple operation accounting per scalar (arithmetic, comparisons, conversions); not measured FLOPs.
            per_channel={"offset":19,"minmax":8,"lloyd":19 if a.fit=="ls" else 10,"sym":7}[a.codec]
            h=2048;rot=abs(a.rot)
            enc_ops=h*per_channel+(h*(2*rot-1) if rot else 0)+(h if a.rot>0 else 0)
            dec_ops=2*h+(h*(2*rot-1) if rot else 0)+(h if a.rot>0 else 0)
            records.append(dict(arm=asdict(a),key=a.key,messages=n,packet=wire.nbytes//n,parts=parts4(a,h),relative_sse=err/den,
                measured=perf,static_bytes=(2**a.bits*4 if a.codec=="lloyd" else 0)+rot*rot*4+(h*4 if a.rot>0 else 0),
                input_passes=passes,reference_ops_encode=enc_ops,reference_ops_decode=dec_ops,
                logical_encoder_input_plus_packet_bytes=passes*h*4+wire.nbytes//n,
                logical_decoder_wire_plus_output_bytes=wire.nbytes//n+4*h))
    save(RESULT/"cost.json",dict(source="phase4 dev subsampled sender returns",width=2048,rows=records))
if __name__=="__main__":main()

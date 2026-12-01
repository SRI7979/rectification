"""Measure both endpoint proxy and packet operations for one decode versus prefill batch."""
import json
from time import perf_counter
import torch
from prediction_capture import RESULT,H,save
from prediction_fit import load,paths,params,shared,WIRE
from prediction_api import dispatch_buckets,predict_endpoint,weights,weights_from_file
from codec import packet,decode
from efficiency import bench
from safetensors.torch import load_file

@torch.inference_mode()
def main():
    torch.set_num_threads(1);layer=8
    data=load("dev",layer);out=[]
    for nt in (1,128):
        t={k:v[:nt] for k,v in data.items()}
        rows,sender,y=paths(t);keys=rows*8+sender
        h=t["h"];g=t["gates"];ids=t["experts"].long()
        def dispatch():
            return list(dispatch_buckets(h,g,ids,keys,8,64,layer,"bf16"))
        bucket=dispatch();ns=sum(len(v[0])*v[1][1].shape[1] for v in bucket)
        for name in ("mean","shared32"):
            w=weights(name,layer)
            def predict(which):
                out=torch.empty_like(y)
                for use,home,remote,_ in bucket:
                    out[use]=predict_endpoint(home if which=="home" else remote,w,8)
                return out
            def encode(x):
                return [packet(a,WIRE,b,c,layer) for a,b,c in zip(x.split(128),rows.split(128),sender.split(128))]
            def reconstruct(buffers):
                return torch.cat([decode(z,WIRE,H) for z in buffers])
            p=predict("sender");base=encode(y);coded=encode(y-p)
            funcs=dict(matched_dispatch_construct=dispatch,home_proxy=lambda:predict("home"),
                 sender_proxy=lambda:predict("sender"),ordinary_encode=lambda:encode(y),ordinary_decode=lambda:reconstruct(base),
                 predictive_encode=lambda:encode(y-predict("sender")),
                 predictive_decode=lambda:predict("home")+reconstruct(coded))
            r=bench(funcs,11)
            rnk=32 if name=="shared32" else 0;nm=len(rows)
            # Current implementation projects each remote input once per endpoint.
            mac=ns*H+nm*2*H*rnk+ns*rnk*rnk # bias accumulation (multiply/add) included
            # Latent gate weighting is a separate operation from bias weighting.
            mac+=ns*rnk
            cold_weight=sum(v.nbytes for v in w.values() if isinstance(v,torch.Tensor))
            used=ids//8!=torch.arange(nt)[:,None]%8
            expert_ids=ids[used].unique().numel()
            touched=2*(expert_ids*(H+rnk*rnk)+2*H*rnk)
            out.append(dict(layer=layer,batch_tokens=nt,messages=nm,remote_expert_slots=ns,method=name,threads=1,
                    instance_return_bytes=sum(z.nbytes for z in coded),dispatch_bytes=sum(x[3].nbytes for x in bucket),
                    dispatch_delta_from_sender_weighted_ordinary=0,independent_endpoint_MACs_each=mac,
                    ideal_home_projection_MACs_saved=(nm-int(rows.unique().numel()))*H*rnk,
                    one_layer_parameters_bytes=cold_weight,all_layer_replica_bytes=cold_weight*16,
                    distinct_parameter_bytes_referenced_per_endpoint=touched,
                    unamortized_BF16_parameter_reads_per_endpoint=2*(ns*H+nm*2*H*rnk+ns*rnk*rnk),bench=r))
    t=load("fit",layer);f=params(t);w=shared(t,f,32,False,layer)
    original=load_file(str(RESULT/"models/shared32"/f"{layer:02d}.safetensors"))
    # Numerically equivalent re-fit can have eigenbasis/fit differences across thread counts;
    # verify byte reproducibility using the exact 2-thread fit setup.
    torch.set_num_threads(2);f=params(t);w=shared(t,f,32,False,layer)
    audit={k:torch.equal(v,w[k]) for k,v in original.items()}
    assert all(audit.values())
    save(RESULT/"cpu_cost.json",dict(cases=out,refit_bitwise_equal=audit,hardware="local Apple M4 CPU",torch=torch.__version__))
    print("Endpoint and packet timing complete; same-seed shared32 refit matches BF16 parameters.")
if __name__=="__main__":main()

"""Fixed-tile projection reuse, a component-only diagnostic on real debug traces."""
from time import perf_counter_ns
import torch
from base import OUT,save
from screen import pairs
from predict import weights,project,endpoints
from prediction_api import dispatch_buckets
from benchmark import timed
TILE=32
def vprojection(h,V):
    out=torch.empty(len(h),V.shape[1]);V=V.float()
    for i in range(0,len(h),TILE):
        n=min(TILE,len(h)-i);b=torch.zeros(TILE,h.shape[-1]);b[:n]=h[i:i+n]
        out[i:i+n]=(b@V)[:n]
    return out
def both(model,l,h,g,ids,keys,reuse):
    n=64 if model=="olmoe" else 32
    wh=weights(model,"shared32",l);ws=weights(model,"shared32",l)
    home=torch.empty(len(keys),h.shape[1]);sender=torch.empty_like(home)
    # Only project home rows that actually participate.
    rows,inverse=(keys//8).unique(sorted=True,return_inverse=True)
    cache=vprojection(h[rows],wh["V"]) if reuse else None
    for i,hf,sf,_ in dispatch_buckets(h,g,ids,keys,8,n,l,"bf16"):
        hh,he,hg,hs=hf;sh,se,sg,ss=sf
        zh=cache[inverse[i]] if reuse else vprojection(hh,wh["V"])
        zs=vprojection(sh,ws["V"])
        j=torch.arange(len(i));home[i]=project(hh,he,hg,wh,j,hs,8,"shared32",zh)
        sender[i]=project(sh,se,sg,ws,j,ss,8,"shared32",zs)
    return sender,home
@torch.inference_mode()
def main():
    torch.set_num_threads(1);result=[]
    for model,layers in [("olmoe",[3,8,15]),("granite",[5,12,23])]:
        for l in layers:
            t,r,s,y=pairs(model,"dev",l);r=r[:96];s=s[:96]
            assert (t["rows"][r].long()==r).all()
            h=t["h"][:int(r.max())+1];g=t["gates"][:len(h)];ids=t["experts"][:len(h)]
            k=r*8+s
            a,b=both(model,l,h,g,ids,k,False);c,d=both(model,l,h,g,ids,k,True)
            assert torch.equal(a,b) and torch.equal(c,d) and torch.equal(a,c)
            standard,_=endpoints(model,"shared32",l,h,g,ids,k,8,64 if model=="olmoe" else 32)
            gap=(a-standard).abs()
            time0=timed(lambda:both(model,l,h,g,ids,k,False),15)
            time1=timed(lambda:both(model,l,h,g,ids,k,True),15)
            result.append(dict(model=model,layer=l,messages=len(r),unique_tokens=len(r.unique()),tile=TILE,
                fixed_tile_reuse_max_endpoint_difference=float((c-d).abs().max()),fixed_tile_on_off_disagreement=float((a-c).abs().max()),
                original_bulk_vs_fixed_tile_max=float(gap.max()),original_bulk_vs_fixed_tile_l2=float(gap.square().sum().sqrt()),
                exact_agreement=True,fixed_tile_full=time0,fixed_tile_reuse=time1,
                home_v_projection_logical_mac_saving=(len(r)-len(r.unique()))*h.shape[1]*32))
    save(OUT/"reuse.json",result)
if __name__=="__main__":main()

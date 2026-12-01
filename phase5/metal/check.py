"""Independent packet decoder, quantizer and recurrent-state checks before timing."""
import json
from unittest.mock import patch
from cases import *
from backend import Device
from wire4 import encode4,decode4
from prediction import grouped
from common import Store
from environment4 import save,filehash

def rms(x):return float(x.double().square().mean().sqrt())
def butterfly(x,rot,inv=False):
    if not rot:return x
    n=abs(rot);dim=x.shape[-1]
    if rot>0 and not inv:x=x*codec.signs(dim)
    v=x.reshape(-1,n);width=1
    while width<n:
        halves=v.reshape(-1,n//(2*width),2,width)
        left,right=halves.unbind(2)
        v=torch.stack((left+right,left-right),2).reshape(-1,n);width*=2
    v=(v*(1/n**.5)).reshape_as(x)
    return v*codec.signs(dim) if rot>0 and inv else v
def check(dev,name,model):
    a=ARMS[name];f=fixture(model,55);w=model_weights(model,5)
    # Exact zero, constant, ramp, typical gated outputs; independent packet arrival permutation.
    f["y"][0]=0;f["y"][1]=.125;f["y"][2,:64]=torch.linspace(-.5,.5,64).bfloat16()
    m,d=f["y"].shape;t=len(f["h"]);keys=f["keys"];r=keys//8;s=keys%8
    flags=torch.tensor(([0,4,8]*m)[:m],dtype=torch.int32) if a.prediction else torch.zeros(m,dtype=torch.int32)
    c=Case(dev,name,f,model,5,flags=flags,weights=w)
    stores=[Store("q8",t,8,d) for _ in range(c.banks)]
    data=[];dev.run(c.sender+c.home) if a.prediction else None
    p=torch.zeros(m,d)
    if a.prediction:
        sp=torch.from_numpy(dev.read(c.predictors[0],(m,d),"f4"))
        hp=torch.from_numpy(dev.read(c.predictors[1],(m,d),"f4"))
        p=grouped(f["h"],f["ids"],f["g"],w|{"kind":"shared"},r,s)
        rel=rms(sp-p)/max(rms(p),1e-12);assert torch.equal(sp,hp) and rel<1e-4,(name,rel)
        p=torch.where((flags==4)[:,None],0,sp*torch.where((flags==8)[:,None],.5,1.))
    else:rel=0.
    for repeat in range(3):
        old=[s0.get(keys) for s0 in stores];u=f["y"].float()-p
        if old:u+=.75*(old[0] if len(old)==1 else .35*old[0]+.65*old[1])
        packet=encode4(u,a,r,s,5);packet[:,14]|=flags.numpy().astype("u1")
        dev.run(c.enc+c.dec+c.combine)
        wire=dev.read(c.wire,(m,c.stride),"u1")
        assert np.array_equal(wire[:,:16],packet[:,:16]),(name,wire[0,:16],packet[0,:16])
        decoded=decode4(wire,a,d,5);gpu=torch.from_numpy(dev.read(c.restored,(m,d),"f4"))
        cpu=decode4(packet,a,d,5)
        scale=max(rms(f["y"].float()),1e-4)
        decoder_rel=rms(gpu-(decoded+p))/scale;codec_rel=rms(decoded-cpu)/scale
        with patch.object(codec,"rotate",butterfly):
            fw_packet=encode4(u,a,r,s,5);fw=decode4(fw_packet,a,d,5)
        fw_rel=rms(decoded-fw)/scale
        trace_rel=rms((decoded-cpu)[3:])/max(rms(f["y"][3:].float()),1e-8)
        assert decoder_rel<1e-5 and fw_rel<.012 and trace_rel<.012,(name,model,repeat,decoder_rel,fw_rel,trace_rel)
        baseline=torch.zeros(t,d)
        for rank in range(8):
            take=s==rank;baseline[r[take]]+=gpu[take]
            lr=f["local_rows"];lr=lr[lr%8==rank];baseline[lr]+=f["local"][lr].float()
        merged=bf(dev.read(c.output,(t,d),"u2"))
        assert torch.equal(merged,baseline.bfloat16().float()),name
        # Decode permuted independently received rows with only receiver metadata and local prediction.
        perm=torch.randperm(m,generator=torch.Generator().manual_seed(901+repeat))
        reverse=np.argsort(perm.numpy());table=c.gather.copy();hit=table>=0;table[hit]=reverse[table[hit]]
        from backend import Step
        shuffled=Step.from_buffer_copy(c.combine[0]);shuffled.ids[0]=c.new(wire[perm.numpy()]);shuffled.ids[2]=c.new(table)
        if a.prediction:shuffled.ids[1]=c.new(hp[perm].numpy())
        dev.run([shuffled]);assert torch.equal(bf(dev.read(c.output,(t,d),"u2")),merged)
        state_rel=0.
        for j,store in enumerate(stores):
            beta=(.7,.3)[j] if len(stores)==2 else a.beta
            # Isolate state correctness conditional on transmitted bytes. Next step uses real GPU state.
            ideal=store.put(keys,beta*old[j]+(1-beta)*(u-decoded))
            code=torch.from_numpy(dev.read(c.state[0],(c.banks,t*7,d),"i1")[j].copy())
            meta=torch.from_numpy(dev.read(c.state[1],(c.banks,t*7,d//64),"f2")[j].copy())
            pos=store.positions(keys);actual=(code[pos].float().reshape(m,-1,64)*meta[pos].float()[:,:,None]).flatten(1)
            state_rel=max(state_rel,rms(actual-ideal)/scale)
            assert state_rel<.001,(name,state_rel)
            store.data.copy_(code);store.scales.copy_(meta)
        data.append(dict(layer_visit=repeat+1,payload_equal_fraction=float(np.mean(wire[:,16:]==packet[:,16:])),
            same_wire_decode_relative_rmse=decoder_rel,dense_encoder_relative_rmse_including_edges=codec_rel,recorded_input_relative_rmse=trace_rel,butterfly_encoder_relative_rmse=fw_rel,state_relative_rmse=state_rel))
    c.close();return dict(model=model,name=name,messages=m,width=d,predictor_relative_rmse=rel,visits=data)
if __name__=="__main__":
    torch.set_num_threads(2);dev=Device();results=[]
    for model in ("olmoe","granite"):
        for name in ARMS:
            r=check(dev,name,model);print(model,name,r["visits"][-1],flush=True);results.append(r)
    save(HERE.parent/"results/metal_check.json",dict(device=dev.lib.rl_info(dev.ctx).decode(),cases=results,implementation={x:filehash(HERE/x) for x in ("codec.metal","runtime.mm","backend.py","cases.py")}))
    dev.close()

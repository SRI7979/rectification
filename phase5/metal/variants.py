"""Install transposed predictor weights, fused q8 reads and an optional sender decision."""
from optimized import *
from prediction import grouped
from backend import step
def physical(model,variant,l):
    if variant=="int8":p=HERE.parent/f"algorithms/results/weights/{model}/int8/{l:02}.safetensors"
    elif variant=="shared32":return model_weights(model,l)
    elif variant=="shared8" and model=="olmoe":p=P4/f"prediction_results/models/shared8/{l:02}.safetensors"
    else:p=HERE.parent/f"algorithms/results/weights/{model}/{variant}/{l:02}.safetensors"
    return load_file(str(p))
def install(c,model,variant,l,gating):
    w=physical(model,variant,l);q=variant=="int8";rank=32 if q else w["V"].shape[1]
    prm=list(c.prm);prm[-1]=rank
    for stages,n in ((c.sender,c.m),(c.home,c.t)):
        proj,mix,exp=stages;pi,mi,xi=[list(s.ids)[:s.count] for s in stages]
        weights={}
        for k,old in zip(("V","C","U","b"),(pi[1],mi[4],xi[3],xi[4])):
            v=w[k+"_code"] if q else w[k]
            if k=="V":v=v.T.contiguous()
            weights[k]=(c.new(v.numpy() if q else bits(v)),c.new(w[k+"_scale"].numpy() if q else 4))
            c.dev.release([old]);c.b.remove(old)
        x=c.new(n*rank*4);z=c.new(c.m*rank*4)
        for old in (pi[2],mi[5]):c.dev.release([old]);c.b.remove(old)
        suffix="q" if q else "bf"
        stages[:]=[step("dot_"+suffix,[pi[0],*weights["V"],x],(rank//8,n,256),prm),
                   step("mix_"+suffix,[x,*mi[1:4],*weights["C"],z],(c.m,1,rank),prm),
                   step("expand_"+suffix,[z,*xi[1:3],*weights["U"],*weights["b"],xi[5]],(c.d//64,c.m,64),prm)]
    c.gate=[step("energy_gate",[c.y,c.predictors[0],c.route],(c.m,1,128),prm)] if gating else []
    c.path=c.sender+c.home+c.gate+c.enc+c.combine
    return w

def runone(dev,f,model,name,variant,gating,n):
    c=Case(dev,name,f,model,5);w=install(c,model,variant,5,gating)
    dev.run(c.sender+c.home+c.gate+c.enc)
    s,h=[dev.read(k,(c.m,c.d),"f4") for k in c.predictors]
    if variant=="int8":
        rebuilt={}
        for key in ("V","C","U","b"):
            v=w[key+"_code"];rebuilt[key]=(v.float().reshape(-1,64)*w[key+"_scale"].float().reshape(-1,1)).reshape_as(v).bfloat16()
    else:rebuilt=w
    r=f["keys"]//8;send=f["keys"]%8
    ref=grouped(f["h"],f["ids"],f["g"],rebuilt|{"kind":"shared"},r,send)
    rel=rms(torch.from_numpy(s)-ref)/max(rms(ref),1e-12)
    assert np.array_equal(s,h) and rel<1e-4,(model,variant,n,rel)
    flags=dev.read(c.wire,(c.m,c.stride),"u1")[:,14].copy()
    py=f["y"].float();p=torch.from_numpy(s)
    want=(2*(py*p).sum(1)<p.square().sum(1)).numpy() if gating else np.zeros(n,bool)
    assert np.array_equal(flags,4*want)
    times={}
    for k,path in dict(sender=c.sender,home=c.home,gate=c.gate,path=c.path).items():
        if not path:continue
        cold,_=dev.run(path);dev.run(path,6);gpu,wall=dev.run(path,31)
        times[k]=dict(gpu=summarize(gpu),sync_host=summarize(wall),first_us=float(cold[0]),kernels=len(path))
    res=dict(model=model,name=name,variant=variant,gating=gating,messages=n,relative_rmse=rel,bypassed=int(want.sum()),
        weight_bytes_per_endpoint_layer=sum(v.nbytes for v in w.values()),resident_buffer_bytes=sum(dev.buffers.values()),components=times)
    c.close();return res
if __name__=="__main__":
    torch.set_num_threads(2);dev=ExtendedDevice(["variants.metal"])
    for n in (1,8,32,96,256,1024,4096):
        for model in ("olmoe","granite"):
            f=fixture(model,n)
            for v,g in (("shared32",False),("shared32",True),("int8",False),("shared8",False),("shared16",False)):
                row=runone(dev,f,model,"shared32_plain",v,g,n)
                save(HERE.parent/f"results/variants/{model}-{n:04}-{v}-{int(g)}.json",row)
                print(model,n,v,g,round(row["components"]["path"]["gpu"]["p50_us"]),flush=True)
    dev.close()

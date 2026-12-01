"""Native GPU implementations of the frozen CPU screen's admitted challengers."""
from variants import *
def configure(c,model,variant,l,gating):
    if variant!="mean":return install(c,model,variant,l,gating)
    folder="granite_results" if model=="granite" else "prediction_results"
    w=load_file(str(P4/folder/"models/mean"/f"{l:02d}.safetensors"))
    for stages in (c.sender,c.home):
        proj,mix,exp=stages;pi,mi,xi=[list(s.ids)[:s.count] for s in stages]
        to_free=set(pi+mi+xi)-{xi[1],xi[2],xi[5]}
        c.dev.release(to_free);c.b=[k for k in c.b if k not in to_free]
        stages[:]=[step("expert_mean",[xi[1],xi[2],c.new(bits(w["b"])),xi[5]],(c.d//64,c.m,64),c.prm)]
    c.gate=[step("energy_gate",[c.y,c.predictors[0],c.route],(c.m,1,128),c.prm)] if gating else []
    c.path=c.sender+c.home+c.gate+c.enc+c.combine
    return w
def base_for(name):
    return "shared32_single" if name.endswith("_single") else "shared32_plain"
def names(model):
    frozen=read(HERE.parent/"algorithms/freeze.json")["selection"][model]
    items={}
    if frozen["simplification"]:
        variant=frozen["simplification"].split("_")[0];items["new_"+variant]=(variant,False)
    for variant,reason in frozen["gates"].items():
        if reason["admitted"] and reason["dev_best"].endswith("_energy"):items["new_"+variant+"_energy"]=(variant,True)
    if frozen["single_history_energy_gain"]>=.01:items["new_shared32_energy_single"]=("shared32",True)
    return items
if __name__=="__main__":
    torch.set_num_threads(2);dev=ExtendedDevice(["variants.metal","mean.metal"])
    for model in ("granite","olmoe"):
        for label,(variant,gating) in names(model).items():
            for n in (1,8,32,96,256,1024,4096):
                f=fixture(model,n);c=Case(dev,base_for(label),f,model,5);w=configure(c,model,variant,5,gating)
                dev.run(c.sender+c.home+c.gate+c.enc);s,h=[dev.read(k,(n,c.d),"f4") for k in c.predictors]
                assert np.array_equal(s,h)
                if variant=="mean":
                    ref=grouped(f["h"],f["ids"],f["g"],w|{"kind":"mean"},f["keys"]//8,f["keys"]%8,8)
                    assert rms(torch.from_numpy(s)-ref)/max(rms(ref),1e-12)<1e-5
                flags=dev.read(c.wire,(n,c.stride),"u1")[:,14];pred=torch.from_numpy(s)
                expected=((2*(f["y"].float()*pred).sum(1)<pred.square().sum(1)).numpy()*4 if gating else np.zeros(n))
                assert np.array_equal(flags,expected)
                out={}
                for key,seq in dict(path=c.path,sender=c.sender,home=c.home,gate=c.gate,encode=c.enc,combine=c.combine).items():
                    if seq:
                        dev.run(seq,6);gpu,wall=dev.run(seq,31)
                        out[key]=dict(gpu=summarize(gpu),sync_host=summarize(wall),kernels=len(seq))
                save(HERE.parent/f"results/challenger/{model}-{n:04}-{label}.json",dict(name=label,model=model,messages=n,
                      components=out,resident_buffer_bytes=sum(dev.buffers.values()),weight_bytes_per_endpoint_layer=sum(v.nbytes for v in w.values()),
                      scan_extra=("dynamic sender gate" if gating else "none"),bypassed=int(np.sum(flags==4))))
                c.close()
    dev.close()

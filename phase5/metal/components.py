"""Isolated timings with explicit intermediate buffers, separate from fused path latency."""
from optimized import *
from backend import step
def profile(dev,model,n):
    f=fixture(model,n);c=Case(dev,"shared32_single",f,model,5);d=c.d;j=n*d;grid=(d//64,n,64)
    u,x,q=[c.new(j*4) for _ in range(3)];codes=c.new(j);s,b=c.new(j//16),c.new(j//16);packed=c.new(j//4)
    kernels=dict(subtract_p=[c.y,c.predictors[0],u],apply_history=[u,c.route,*c.state,x],
                 fit_codes=[x,codes,s,b],pack_only=[codes,packed],restore_local=[codes,s,b,q],
                 store_history=[x,q,c.route,*c.state],add_p=[q,c.predictors[1],c.restored])
    dev.run(c.sender+c.home)
    stages=[step(k,v,grid,c.prm) for k,v in kernels.items()]
    dev.run(stages);cpu=torch.from_numpy(dev.read(x,(n,d),"f4"))
    from wire4 import encode4,decode4
    ref=encode4(cpu,c.a,f["keys"]//8,f["keys"]%8,5)
    actual=dev.read(packed,(n,d//4),"u1")
    qgpu=torch.from_numpy(dev.read(q,(n,d),"f4"));rel=rms(qgpu-decode4(ref,c.a,d,5))/max(rms(cpu),1e-12)
    assert np.mean(actual==ref[:,16:16+d//4])>.999 and rel<.012
    times={}
    for k,st in zip(kernels,stages):
        first,_=dev.run([st]);dev.run([st],6);gpu,wall=dev.run([st],31)
        times[k]=dict(first_us=float(first[0]),gpu=summarize(gpu),sync_host=summarize(wall))
    c.close();return dict(model=model,messages=n,width=d,quant_relative_rmse=rel,components=times)
if __name__=="__main__":
    dev=ExtendedDevice(["diagnostic.metal"]);torch.set_num_threads(2)
    for model in ("olmoe","granite"):
        for n in (1,8,32,96,256,1024,4096):
            save(HERE.parent/f"results/stages/{model}-{n:04}.json",profile(dev,model,n))
    dev.close()

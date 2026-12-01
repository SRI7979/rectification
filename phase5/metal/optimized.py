"""Tiled FP32 SIMD-group predictor and native-device parity and timing experiment."""
from bench import *
from backend import step
from check import rms
class ExtendedDevice(Device):
    def __init__(self,extensions):
        super().__init__();self.close()
        self.ctx=self.lib.rl_open(b"\n".join((HERE/f).read_bytes() for f in ["codec.metal",*extensions]))
        if not self.ctx:raise RuntimeError(self.lib.rl_error().decode())

def replace_path(c):
    for stages,n in ((c.sender,c.m),(c.home,c.t)):
        proj,mix,expand=stages
        pp=list(c.prm);pp[4]=n
        stages[:]=[step("tile_project",list(proj.ids)[:proj.count],(1,(n+7)//8,128),pp),mix,
                   step("tile_expand",list(expand.ids)[:expand.count],(c.d//32,(c.m+7)//8,128),c.prm)]
    c.path=c.sender+c.home+c.enc+c.combine

def check_and_time(dev,f,name,model,n):
    c=Case(dev,name,f,model,5);dev.run(c.sender+c.home);shape=(c.m,c.d)
    scalar=dev.read(c.predictors[0],shape,"f4")
    replace_path(c);dev.run(c.sender+c.home)
    s,h=[dev.read(k,shape,"f4") for k in c.predictors]
    rel=float(np.linalg.norm(s-scalar)/max(np.linalg.norm(scalar),1e-12))
    # Home and expert use identical 8-row tiling even when the row counts differ.
    assert np.array_equal(s,h) and rel<1e-4,(n,rel,np.max(np.abs(s-h)))
    times={}
    for k,path in dict(sender=c.sender,home=c.home,path=c.path,project=[c.sender[0]],mix=[c.sender[1]],expand=[c.sender[2]]).items():
        cold,_=dev.run(path);dev.run(path,6);gpu,wall=dev.run(path,31)
        times[k]=dict(gpu=summarize(gpu),sync_host=summarize(wall),first_us=float(cold[0]),kernels=len(path))
    c.close()
    return dict(name=name,model=model,messages=n,predictor_relative_rmse=rel,endpoint_max=0,components=times)
if __name__=="__main__":
    torch.set_num_threads(2);dev=ExtendedDevice(["optimized.metal"])
    for model in ("olmoe","granite"):
        for n in (1,8,32,96,256,1024,4096):
            f=fixture(model,n)
            for name in ("shared32_plain","shared32_single","shared32_cr"):
                result=check_and_time(dev,f,name,model,n)
                save(HERE.parent/f"results/tiled/{model}-{n:04}-{name}.json",result)
                print(model,n,name,result["components"]["path"]["gpu"]["p50_us"],flush=True)
    dev.close()

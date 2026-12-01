"""Gain-zero specialization and FP32 residual identity on a real GPU."""
from optimized import *
from backend import step
from environment4 import filehash
def run():
    dev=Device();dev.close();src=(HERE/"codec.metal").read_text();needle="if(B)u+=.75f*"
    assert src.count(needle)==1
    source=(src.replace(needle,"if(B)u+=0.f*")+"\n"+(HERE/"diagnostic.metal").read_text()).encode()
    dev.ctx=dev.lib.rl_open(source)
    if not dev.ctx:raise RuntimeError(dev.lib.rl_error().decode())
    rows=[]
    for model in ("olmoe","granite"):
        f=fixture(model,96);n,d=f["y"].shape
        for state,plain in (("phase3_cr","fitted2"),("shared32_single","shared32_plain"),("rotated_dual","rotated2"),("wide3_cr","wide3_plain")):
            c=Case(dev,state,f,model,5);p=Case(dev,plain,f,model,5)
            if c.sender:dev.run(c.sender+c.home+p.sender+p.home)
            for _ in range(3):
                dev.run(c.enc+c.combine+p.enc+p.combine)
                assert np.array_equal(dev.read(c.wire,(n,c.stride),"u1"),dev.read(p.wire,(n,p.stride),"u1"))
                assert np.array_equal(dev.read(c.output,(c.t,d),"u2"),dev.read(p.output,(p.t,d),"u2"))
            nonzero=np.count_nonzero(dev.read(c.state[0],(c.banks,c.t*7,d),"i1"));assert nonzero
            rows.append(dict(model=model,state=state,comparison=plain,identical_three_visits=True,nonzero_history_codes=int(nonzero)))
            c.close();p.close()
        c=Case(dev,"shared32_plain",f,model,5);u=c.new(n*d*4);out=c.new(n*d*4)
        grid=(d//64,n,64)
        dev.run(c.sender+c.home+[step("subtract_p",[c.y,c.predictors[0],u],grid,c.prm),step("add_p",[u,c.predictors[1],out],grid,c.prm)])
        y=f["y"].float().numpy();p=dev.read(c.predictors[0],(n,d),"f4");z=dev.read(out,(n,d),"f4");diff=np.abs(z-y)
        bound=2*np.finfo("f4").eps*(abs(y)+2*abs(p));assert np.all(diff<=bound)
        rows.append(dict(model=model,control="unquantized FP32 predictive residual",max_abs=float(diff.max()),max_bound_fraction=float((diff/np.maximum(bound,1e-30)).max()),exact_BF16=bool(np.array_equal(bits(torch.from_numpy(z)),bits(f["y"])))))
        c.close()
    save(HERE.parent/"results/metal_controls.json",dict(test_shader_sha256=hashlib.sha256(source).hexdigest(),implementation_source=filehash(HERE/"codec.metal"),rows=rows))
    dev.close()
if __name__=="__main__":torch.set_num_threads(1);run()

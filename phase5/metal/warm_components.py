"""Profile encoder/decoder components with populated real predictions on both endpoints."""
from bench import *
if __name__=="__main__":
    torch.set_num_threads(2);dev=Device()
    for model in ("olmoe","granite"):
        for n in (1,8,32,96,256,1024,4096):
            f=fixture(model,n)
            for name in ("shared32_plain","shared32_single","shared32_cr"):
                c=Case(dev,name,f,model,5);dev.run(c.sender+c.home+c.enc)
                out={}
                for part,seq in dict(encode=c.enc,decode=c.dec,combine=c.combine).items():
                    dev.run(seq,6);gpu,wall=dev.run(seq,31)
                    out[part]=dict(gpu=summarize(gpu),sync_host=summarize(wall),kernels=len(seq))
                save(HERE.parent/f"results/metal_warm/{model}-{n:04}-{name}.json",dict(model=model,name=name,messages=n,components=out))
                c.close()
    dev.close()

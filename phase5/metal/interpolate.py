"""Check local cost predictions on remote-return counts outside the registered sweep."""
from bench import *
if __name__=="__main__":
    torch.set_num_threads(2);dev=Device();rows=[]
    for model in ("olmoe","granite"):
        for n,lo,hi in ((64,32,96),(512,256,1024)):
            f=fixture(model,n)
            for name in ARMS:
                source=lambda k:read(HERE.parent/f"results/metal/{model}-{k:04}-{name}.json")["components"]["path"]["gpu"]["p50_us"]
                guess=source(lo)+(source(hi)-source(lo))*(n-lo)/(hi-lo)
                c=Case(dev,name,f,model,5);dev.run(c.path,6);gpu,wall=dev.run(c.path,31);c.close()
                rows.append(dict(model=model,name=name,messages=n,lower=lo,upper=hi,predicted_us=guess,measured=summarize(gpu),
                                 sync_host=summarize(wall),relative_error=guess/float(np.median(gpu))-1))
    save(HERE.parent/"results/interpolation.json",dict(hypothesis="piecewise linear interpolation in message count of prior resident p50, fixed before timing",rows=rows))
    dev.close()

"""A logical read+write streaming benchmark to calibrate local memory cost estimates."""
from optimized import *
from backend import step
dev=ExtendedDevice(["stream.metal"]);rows=[]
for size in (4,16,64,128):
    n=size*(1<<20);inp=np.random.default_rng(51045).integers(0,256,n,dtype=np.uint8)
    a=dev.buf(inp);b=dev.buf(n);st=step("stream_copy",[a,b],(n//16//256,1,256),[0]*8)
    dev.run([st],6);g,w=dev.run([st],31)
    assert np.array_equal(dev.read(b,n,"u1"),inp)
    rows.append(dict(MiB=size,gpu=summarize(g),sync_host=summarize(w),logical_GBs=2*n/np.median(g)/1000))
    dev.release([a,b])
dev.close();save(HERE.parent/"results/stream.json",rows)

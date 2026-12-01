"""Instrument explicit MTLBuffer lengths throughout construction and teardown of a case."""
from challenger import *
class Meter(ExtendedDevice):
    def __init__(self):
        super().__init__(["variants.metal","mean.metal"]);self.current=0;self.peak=0
    def buf(self,value):
        k=super().buf(value)
        self.current+=max(4,self.buffers[k]);self.peak=max(self.peak,self.current)
        return k
    def release(self,keys):
        ids=list(keys);self.current-=sum(max(4,self.buffers[k]) for k in ids);super().release(ids)
def main():
    dev=Meter();torch.set_num_threads(1);rows=[]
    for model in ("olmoe","granite"):
        for n in (1,8,32,96,256,1024,4096):
            f=fixture(model,n)
            for label in [*ARMS,*names(model)]:
                assert dev.current==0;dev.peak=0
                c=Case(dev,label if label in ARMS else base_for(label),f,model,5)
                if label not in ARMS:
                    variant,gated=names(model)[label]
                    configure(c,model,variant,5,gated)
                rows.append(dict(model=model,name=label,messages=n,peak_live_MTLBuffer_B=dev.peak,
                    resident_after_staging_B=dev.current,excess_during_constructor_B=dev.peak-dev.current))
                c.close()
    dev.close();save(HERE.parent/"results/metal_allocations.json",rows)
if __name__=="__main__":main()

"""Exploratory development-only fixed precision allocation, with matched plain/CR pairs."""
from dataclasses import dataclass,asdict,replace
from unittest.mock import patch
from common import CACHE,OUT,dev_items,locked,runner,seed_model
from codec import Arm
from live import State
from stages import native,cr,trace_finalists

@dataclass(frozen=True)
class Scheduled(Arm):
    high_layers: tuple = ()
    @property
    def key(self):
        return super().key+"_3bit_"+"-".join(str(n) for n in self.high_layers)

class LayerSchedule(State):
    def combine(self,values,ids,nexperts):
        original=self.arm
        if isinstance(original,Scheduled) and len(self.ids)-1 in original.high_layers:
            self.arm=replace(original,bits=3)
        try:
            return super().combine(values,ids,nexperts)
        finally:
            self.arm=original

def run():
    if (OUT/"freeze.json").exists():raise ValueError("Development is sealed")
    _,low,_=trace_finalists(2)
    assert low.group==32
    arms=[native]
    for layers in ((),(15,),(14,15),(12,13,14,15),(0,1),(7,8)):
        for base in (low,cr(low)):
            arms.append(Scheduled(**asdict(base),high_layers=layers))
    items=dev_items(2,6,64)
    locked(OUT/"mixed_plan.json",dict(arms=[dict(asdict(a),high_layers=list(getattr(a,"high_layers",()))) for a in arms],items=items))
    dest=OUT/"mixed"
    if all((dest/(a.key+".json")).exists() for a in arms):return
    from layers import evaluate
    evaluate(seed_model(CACHE),items,arms,dest,LayerSchedule)
if __name__=="__main__":run()

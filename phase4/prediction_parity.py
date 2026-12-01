"""End-to-end unquantized residual controls. Recreate the baseline BF16 receive format."""
from dataclasses import dataclass
from unittest.mock import patch
import numpy as np
import torch
from prediction_capture import RESULT,H,CACHE,seed_model,save,HERE
from prediction_api import endpoints
from common import runner,read
from communication import expert_forward
import layers

@dataclass(frozen=True)
class TestArm:
    method:str

class TestState:
    def __init__(self,arm,mask):
        self.arm=arm;self.mask=mask;self.mode="proof"
        self.ids=[];self.w=self.h=None
        self.checked=[]

    def record(self,w,ids):
        self.ids.append(ids.byte());self.w=w

    def combine(self,values,ids,nexperts):
        layer=len(self.ids)-1
        tok=torch.where(self.mask.flatten())[0]
        keys=(tok[:,None]*8+ids[tok]//8).flatten()
        active,inv=keys.unique(sorted=True,return_inverse=True)
        y=torch.zeros(len(active),H).index_add_(0,inv,values[tok].flatten(0,1).float()).bfloat16().float()
        rows=active//8;remote=active%8!=rows%8
        if self.arm.method!="grouped":
            source,home=endpoints(self.arm.method,layer,self.h,self.w,ids,active[remote],8,nexperts)
            assert torch.equal(source,home)
            original=y[remote];res=(original-source).float()
            blob=res.numpy().astype("<f4").tobytes()
            restored=home+torch.from_numpy(np.frombuffer(blob,dtype="<f4").copy()).reshape_as(res)
            self.checked.append(dict(max_FP32_error=float((restored-original).abs().max()),
                                unequal_after_BF16_cast=int((restored.bfloat16()!=original.bfloat16()).sum())))
            y[remote]=restored.bfloat16().float()
        return torch.zeros(len(values),H).index_add_(0,rows,y).bfloat16()

def instrument(block,h,st):
    st.h=h.flatten(0,1)
    return expert_forward(block,h,st)

@torch.inference_mode()
def main():
    m=seed_model(CACHE);torch.set_num_threads(1)
    row=read(HERE/"results/dev.json")["items"][0]
    batch=runner.Batch(m,[dict(row,ids=row["ids"][:8])],RESULT)
    output={}
    with patch.object(layers,"expert_forward",instrument):
        for arm,st,y,t in layers.streams(m,batch,[TestArm(n) for n in ("grouped","mean","shared32")],TestState):
            if arm.method=="grouped":
                ref=y.detach().clone();routes=torch.stack(st.ids)
            r=torch.stack(st.ids)
            diff=y.float()-ref.float()
            output[arm.method]=dict(seconds=t,matched_logits=int((diff==0).sum()),all_logits=diff.numel(),
                    rmse=float(diff.square().mean().sqrt()),changed_route_ids=int((r!=routes).sum()),layers=st.checked)
            assert (diff==0).all() and torch.equal(r,routes)
    save(RESULT/"full_precision_model_parity.json",dict(items=batch.items,outputs=output,threads=1))
    print("Every logit and router ID matched grouped BF16 for both predictions.")
if __name__=="__main__":main()

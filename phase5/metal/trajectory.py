"""Localize CPU/Metal differences on identical live layer inputs, before downstream rerouting."""
from model import *
from granite_eval import adapter
from check import rms
@torch.inference_mode()
def one(model,net,device,name,items):
    a=ARMS[name];mask=torch.ones(1,len(items),dtype=torch.bool);ids0=torch.tensor([items]);ref=State4(a,mask)
    class Shadow(MetalState):
        def combine(self,value,ids,nexperts):
            # Both histories receive their own implementation's innovation on the same sequence of input layers.
            ref.h=self.h;ref.record(self.gates,ids)
            expected=ref.combine(value,ids,nexperts)
            actual=super().combine(value,ids,nexperts)
            d=actual.float()-expected.float()
            rows.append(dict(layer=len(self.ids)-1,relative_l2=rms(d)/max(rms(expected.float()),1e-12),max_abs=float(d.abs().max()),
                        differing_channels=int(d.count_nonzero()),total_channels=d.numel()))
            return actual
    rows=[];st=Shadow(device,name,mask,model)
    if model=="granite":
        with patch.object(prediction_api,"weights",granite_weights):granite_forward(net,ids0,adapter(st))
    else:
        from types import SimpleNamespace
        def hook(b,x,state):
            if a.prediction:state.h=x.flatten(0,1)
            return expert_forward(b,x,state)
        with patch.object(layers,"expert_forward",hook):
            next(layers.streams(net,SimpleNamespace(ids=ids0,mask=mask),[a],lambda *_:st))
    st.close();return rows
if __name__=="__main__":
    dev=Device()
    for model in ("granite","olmoe"):
        net=granite_load() if model=="granite" else seed_model(CACHE4)
        tok=AutoTokenizer.from_pretrained(GRANITE_CACHE if model=="granite" else CACHE4,local_files_only=True)
        doc=read(P4/"results/dev.json")["items"][0];ids=tok(doc["text"],add_special_tokens=False)["input_ids"][:24]
        torch.set_num_threads(2)
        for name in ("grouped_bf16","shared32_plain","shared32_single","rotated_dual","wide3_cr"):
            out=one(model,net,dev,name,ids)
            save(HERE.parent/f"results/same_input/{model}-{name}.json",dict(rows=out,document=doc["id"],ids=ids))
            print(model,name,max(r["relative_l2"] for r in out),flush=True)
        del net
    dev.close()

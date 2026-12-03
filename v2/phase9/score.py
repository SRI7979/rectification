"""One paired full-model pass per arm. Commit each article atomically."""
import argparse
from unittest.mock import patch
from core9 import *
sys.path.insert(0,str(ROOT/'phase8/codec'))
import live,torch
from torch.nn.functional import cross_entropy

@torch.inference_mode()
def run(m,stage,worker=0,workers=1):
    best=read(H/'tables'/(m+'.json'))['best'];coder=Codec(m,best)
    schedules=read(H/'sensitivity'/(m+'.json'))['schedules']
    joint=live.baselines(m)['fp8_fp8']
    if stage=='dev':
        docs=read(ROOT/'phase8/codec/dev/articles.json')['items']
        methods={'base':joint,**schedules}
    else:
        reg=read(H/'freeze.json')
        assert all(sha(H/p)==v for p,v in reg['files'].items())
        docs=read(H/'fresh.json')[:416 if m=='olmoe' else 368]
        methods={'base':joint,'A':joint}
        if reg['finalists'][m]:methods['B']=schedules[reg['finalists'][m]]
    directory=H/stage/m
    dest=lambda j:directory/f'{j:04}.json'
    net=None
    batch_size=8 if stage=='confirm' else 4
    for start in range(worker*batch_size,len(docs),workers*batch_size):
        indices=[j for j in range(start,min(start+batch_size,len(docs))) if not dest(j).exists()]
        if not indices:continue
        if net is None:net=live.prior.load(m,2)
        items=[dict(id=docs[j]['id'],cluster=docs[j]['cluster'],ids=docs[j]['ids' if m=='olmoe' else 'granite_ids']) for j in indices]
        batch=live.prior.shared.runner.Batch(net,items,H)
        adjustments={name:np.zeros((2,len(items)),np.int64) for name in methods}
        class State(live.State):
            def run(self,block,h):
                if self.method.name=='base':return super().run(block,h)
                orig=live.packets.legacy.encode
                def encode(x,ids,gates,extra,rows,peer,layer,fmt,returning=False):
                    wire=orig(x,ids,gates,extra,rows,peer,layer,fmt,returning)
                    assert fmt=='fp8'
                    sizes,restored=coder.call(layer,int(returning),wire,x.shape[-1])
                    np.add.at(adjustments[self.method.name][int(returning)],rows.numpy()//batch.ids.shape[1],sizes-wire.shape[1])
                    return restored
                with patch.object(live.packets.legacy,'encode',encode),patch.object(live.prior.side,'encode',encode):
                    return super().run(block,h)
        def init(method,mask,model,endpoint):return State(method,mask,model,None)
        results=[{} for _ in indices]
        with patch.object(live.prior,'State',init):
            arms=[live.Method(k,tuple(v)) for k,v in methods.items()]
            for method,y,st in live.prior.outputs(net,m,batch,arms):
                name=method.name
                if name=='base':ref=y
                if name=='A':assert torch.equal(y.view(torch.uint8),ref.view(torch.uint8))
                for j,it in enumerate(items):
                    n=len(it['ids'])-1
                    native=np.array([sum(a[key][j] for a in st.layers) for key in ('dispatch_bytes','return_bytes')],dtype=np.int64)
                    sent=native+adjustments[name][:,j]
                    results[j][name]=dict(nll=float(cross_entropy(y[j,:n].double(),batch.ids[j,1:n+1],reduction='sum')),
                        bytes=int(sent.sum()),raw=int(native.sum()),dispatch=int(sent[0]),combine=int(sent[1]))
        for j,it,arms in zip(indices,items,results):
            save(dest(j),dict(id=it['id'],tokens=len(it['ids'])-1,arms=arms,logit_exact=('A' in methods)))
        print(m,stage,indices,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('model');p.add_argument('stage');p.add_argument('--worker',type=int,default=0);p.add_argument('--workers',type=int,default=1)
    a=p.parse_args();run(a.model,a.stage,a.worker,a.workers)

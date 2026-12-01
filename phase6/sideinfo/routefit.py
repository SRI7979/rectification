"""Fit router predictors to disjoint historical fit captures. No decoder forward or test data."""
from functools import lru_cache
import argparse
import torch
from safetensors import safe_open
from safetensors.torch import load_file,save_file
from shared import HERE,OUT,P4,CACHE4,read,write,filehash
import prediction_api
from prediction_fit import load

@lru_cache(None)
def factors(layer):
    return load_file(str(HERE/'weights'/f'{layer:02}.safetensors'))

def feature(kind,gate,other):
    g=gate.float().clamp_min(1e-12).log()[:,None]
    return torch.cat([g,other.float()],1) if kind!='route' else g

def projects(logits,w):
    return ((logits.float()-w['center'].float())@w['proj'].float()).bfloat16()

def predict(kind,ids,gates,extra,w):
    # Aggregate the expert-local latent responses before a single shared expansion.
    result=torch.zeros(len(ids),w['basis'].shape[-1])
    z=torch.zeros(len(ids),w['basis'].shape[0])
    for j in range(ids.shape[1]):
        e=ids[:,j].long();g=gates[:,j].float()
        x=feature(kind,g,extra)
        latent=torch.bmm(x[:,None,:],w[kind+'_coef'][e].float()).squeeze(1)+w[kind+'_bias'][e].float()
        z+=g[:,None]*latent
        result+=g[:,None]*w['mean'][e].float()
    return result+z@w['basis'].float()

@torch.inference_mode()
def fit():
    torch.set_num_threads(2)
    train=read(P4/'results/fit.json');dev=read(P4/'results/dev.json')
    assert set(d['cluster'] for d in train['items']).isdisjoint(d['cluster'] for d in dev['items'])
    cache=read(CACHE4/'model.safetensors.index.json')['weight_map'];params={}
    records=[]
    for layer in range(16):
        gate_name=f'model.layers.{layer}.mlp.gate.weight'
        with safe_open(str(CACHE4/cache[gate_name]),framework='pt') as f:gate=f.get_tensor(gate_name)
        t=load('fit',layer)
        logits=torch.nn.functional.linear(t['h'],gate).bfloat16()
        basis=prediction_api.weights('shared32',layer)['U'][:8].contiguous()
        L=logits.float();center=L.mean(0).bfloat16()
        lam,V=torch.linalg.eigh((L-center.float()).T@(L-center.float()))
        w={'center':center,'proj':V[:,-8:].bfloat16().contiguous(),'basis':basis,
           'mean':prediction_api.weights('mean',layer)['b'].contiguous()}
        Z=projects(logits,w);N=gate.shape[0]
        for kind,extra in [('route',torch.empty(len(L),0)),('paid',Z),('oracle',logits)]:
            C=torch.zeros(N,extra.shape[1]+1,8);B=torch.zeros(N,8)
            for e in range(N):
                i,j=torch.where(t['experts']==e)
                if not len(i):continue
                gate_values=t['gates'][i,j].float()
                a=gate_values.square();a/=a.sum()
                X=feature(kind,gate_values,extra[i])
                target=(t['raw'][i,j].float()-w['mean'][e].float())@basis.float().T
                xm=a@X;ym=a@target
                X-=xm;target-=ym
                cov=X.T@(a[:,None]*X)
                C[e]=torch.linalg.solve(cov+torch.eye(len(cov))*(.125*cov.diag().mean()+1e-7),X.T@(a[:,None]*target)).bfloat16().float()
                B[e]=ym-xm@C[e]
            w[kind+'_coef']=C.bfloat16();w[kind+'_bias']=B.bfloat16()
        dest=HERE/'weights'/f'{layer:02}.safetensors';dest.parent.mkdir(exist_ok=True)
        save_file(w,str(dest));params[dest.name]=filehash(dest)
        # Compare to the actual archived IDs and gates to detect imprecise router reconstructions.
        native=torch.softmax(logits.float(),dim=-1).topk(8,dim=-1)
        gates=native.values
        if read(CACHE4/'config.json').get('norm_topk_prob',False):gates=gates/gates.sum(dim=-1,keepdim=True)
        records.append(dict(layer=layer,positions=len(t['h']),top8_exact=torch.equal(native.indices,t['experts'].long()),gate_exact=torch.equal(gates.bfloat16(),t['gates'])))
        assert records[-1]['top8_exact'] and records[-1]['gate_exact'],records[-1]
        del t
        print('fit',layer,flush=True)
    write(OUT/'fit.json',dict(fit_sha256=filehash(P4/'results/fit.json'),source=filehash(HERE/'routefit.py'),artifacts=params,layers=records))
if __name__=='__main__':fit()

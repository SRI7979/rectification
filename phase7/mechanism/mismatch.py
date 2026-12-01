"""Replay the frozen OLMoE receiver-only intervention and compare its trajectory with matched prediction."""
import argparse
from contextlib import ExitStack
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'phase6/sideinfo'))
from live_api import streams,documents,provenance
from shared import CACHE4,runner
from layer import ARMS
from environment4 import seed_model

MATCH='bf16_shared32_single'
INJECT='bf16_home_injected'


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def logit_decomposition(z,changed,labels):
    """Exact NLL change = first-order change + KL(old || new), evaluated separately."""
    a,b=z.double(),changed.double()
    old=a.log_softmax(-1);new=b.log_softmax(-1)
    weights=old.exp()
    dz=b-a
    index=labels[:,None]
    linear=(weights*dz).sum(-1)-dz.gather(1,index).squeeze(-1)
    kl=(weights*(old-new)).sum(-1)
    observed=(old-new).gather(1,index).squeeze(-1)
    assert torch.allclose(observed,linear+kl,rtol=2e-10,atol=2e-12)
    assert kl.min()>=-2e-13
    return dict(targets=len(labels),loss_original=float(-old.gather(1,index).sum()),
                loss_injected=float(-new.gather(1,index).sum()),loss_delta=float(observed.sum()),
                linear=float(linear.sum()),kl=float(kl.sum()),max_identity_error=float((observed-linear-kl).abs().max()),
                logit_delta_sse=float(dz.square().sum()),logit_count=dz.numel())


class Observations:
    def __init__(self,docs):
        self.rows=[dict(id=d['id'],cluster=d['cluster'],layers=[{} for _ in range(16)]) for d in docs]
        self.lengths=[len(d['ids']) for d in docs]
        self.old={}

    def hook(self,layer,name,take_input):
        def compare(module,inputs,output):
            x=inputs[0] if take_input else output[0]
            key=layer,name
            if key not in self.old:
                self.old[key]=x.detach().clone()
                return
            old=self.old.pop(key)
            for i,n in enumerate(self.lengths):
                a=old[i,:n].double();b=x[i,:n].double()
                self.rows[i]['layers'][layer][name]=dict(source_sse=float(a.square().sum()),
                    delta_sse=float((b-a).square().sum()),elements=a.numel())
        return compare


def aggregate(rows):
    out=[]
    for l in range(16):
        ds=[r['layers'][l] for r in rows]
        q=dict(layer=l)
        for name in ('block_input','expert_input','expert_output','block_output'):
            x=sum(v[name]['delta_sse'] for v in ds);v=sum(t[name]['source_sse'] for t in ds)
            q[name+'_relative_rms']=math.sqrt(x/max(v,1e-30))
            q[name+'_absolute_rms']=math.sqrt(x/sum(t[name]['elements'] for t in ds))
        q['changed_topk_fraction']=sum(r['route_changed'] for r in ds)/sum(r['route_sets'] for r in ds)
        q['mismatch_to_predictor_rms']=math.sqrt(sum(r['mismatch_sse'] for r in ds)/sum(r['prediction_signal_sse'] for r in ds))
        q['mismatch_to_innovation_rms']=math.sqrt(sum(r['mismatch_sse'] for r in ds)/sum(r['quantization_sse'] for r in ds))
        out.append(q)
    n=np.array([r['ce']['targets'] for r in rows])
    ix=np.random.default_rng(72588).integers(len(n),size=(20000,len(n)))
    delta={}
    for name in ('loss_delta','linear','kl'):
        val=np.array([r['ce'][name] for r in rows])
        delta[name]=dict(point=float(val.sum()/n.sum()),paired_bootstrap95=np.quantile(
                         val[ix].sum(1)/n[ix].sum(1),[.025,.975]).tolist())
    return dict(layers=out,targets=int(n.sum()),articles=len(rows),ce=delta)


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--threads',type=int,default=2)
    a=p.parse_args()
    if a.output.exists():raise ValueError('Select a new output file')
    net=seed_model(CACHE4);torch.set_num_threads(a.threads)
    arms=[next(c for c in ARMS if c.name==k) for k in (MATCH,INJECT)]
    docs=documents();result=[];sources=provenance()
    for j in range(3):
        subset=docs[4*j:4*j+4]
        batch=runner.Batch(net,subset,HERE)
        historical=ROOT/'phase6/sideinfo/results'/f'dev-{j}.json'
        original=json.loads(historical.read_text())
        assert original['inputs']==batch.tag
        sources[str(historical.relative_to(ROOT))]=sha(historical)
        traces=Observations(subset)
        with ExitStack() as hooks:
            for l,block in enumerate(net.model.layers):
                for name,mod,before in [('block_input',block,True),('expert_input',block.mlp,True),
                                        ('expert_output',block.mlp,False),('block_output',block,False)]:
                    hooks.callback(mod.register_forward_hook(traces.hook(l,name,before)).remove)
            for key,y,state in streams(net,{c.name:(batch.ids,batch.mask) for c in arms},arms):
                routes=torch.stack(state.ids).reshape(16,*batch.ids.shape,8)
                if key==MATCH:
                    z=y;r0=routes
                    continue
                assert key==INJECT and not traces.old
                for i,d in enumerate(subset):
                    n=len(d['ids'])
                    r=traces.rows[i]
                    r['ce']=logit_decomposition(z[i,:n-1],y[i,:n-1],batch.ids[i,1:n])
                    for ref,key in [('loss_original',MATCH),('loss_injected',INJECT)]:
                        old=original['rows'][key]['items'][i]
                        assert (r['id'],r['ce']['targets'])==(old['id'],old['tokens'])
                        assert abs(r['ce'][ref]-old['nll_sum'])<2e-9,(j,i,ref)
                        if key==INJECT:
                            for field in ('mismatch_sse','quantization_sse','prediction_signal_sse'):
                                assert math.isclose(sum(t[field][i] for t in state.layers),old[field],rel_tol=1e-13)
                    for l in range(16):
                        aa=routes[l,i,:n].sort(-1).values;bb=r0[l,i,:n].sort(-1).values
                        r['layers'][l].update(route_sets=n,route_changed=int((aa!=bb).any(-1).sum()),
                            **{k:state.layers[l][k][i] for k in ('messages','mismatch_sse','quantization_sse','prediction_signal_sse')})
        result.extend(traces.rows)
        print('paired mismatch batch',j,flush=True)
    summary=aggregate(result)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(dict(scope='historical OLMoE development intervention replay',source=sha(Path(__file__)),
        sources=sources,study_digest=sha(HERE/'MISMATCH_DESIGN.md'),arms=[MATCH,INJECT],articles=result,summary=summary),indent=2,allow_nan=False)+'\n')
    print(summary['ce'],flush=True)


if __name__=='__main__':main()

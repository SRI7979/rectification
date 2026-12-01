"""Real routed OLMoE expert weights and tokens. Test where concatenating GEMMs changes rounding."""
from pathlib import Path
from time import perf_counter
import argparse,sys,json,hashlib,random
import torch
import torch.nn.functional as F
import numpy as np
from safetensors import safe_open
from safetensors.torch import load_file
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'phase4'))
from environment4 import CACHE4,filehash
from study4 import fitted
from wire4 import encode4

def errors(a,b):
    z=(a.float()-b.float()).double()
    return dict(equal_elements=int((z==0).sum()),elements=z.numel(),max_abs=z.abs().max().item(),
                rel_rms=(z.norm()/b.double().norm().clamp_min(1e-20)).item())
def errors64(a,b):
    return ((a-b).norm()/b.norm().clamp_min(1e-20)).item()
def timed(paths,reps,device):
    sync=torch.mps.synchronize if device=='mps' else (lambda:None)
    values={k:[] for k in paths};rng=random.Random(61183)
    for i in range(reps+5):
        names=list(paths);rng.shuffle(names)
        for k in names:
            sync();t=perf_counter();res=paths[k]();sync();ms=(perf_counter()-t)*1e3
            if i>=5:values[k].append(ms)
    return {k:dict(samples_ms=v,p50_ms=float(np.median(v)),p95_ms=float(np.percentile(v,95))) for k,v in values.items()}
def packs(y,px,keys,layer):
    chunks=[]
    for v,k in zip((y-px).split(80),keys.split(80)):
        chunks.append(encode4(v.contiguous(),fitted,k//8,k%8,layer))
    return np.concatenate(chunks)
@torch.inference_mode()
def main():
    ar=argparse.ArgumentParser();ar.add_argument('--device',choices=('cpu','mps'),default='cpu');ar.add_argument('--layer',type=int,default=5)
    a=ar.parse_args();torch.set_num_threads(1);layer=a.layer
    capture=Path.home()/f'Library/Caches/rectification-phase4/pairs/dev/batch00/{layer:02d}.safetensors'
    param=ROOT/f'phase4/prediction_results/models/shared32/{layer:02d}.safetensors'
    data=load_file(str(capture));w=load_file(str(param))
    h=data['h'][:192];ids=data['experts'][:len(h)].long();g=data['gates'][:len(h)]
    D=h.shape[-1];rank=w['V'].shape[1];E=len(w['C'])
    lookup=json.loads((CACHE4/'model.safetensors.index.json').read_text())['weight_map']
    def weight(e,k):
        name=f'model.layers.{layer}.mlp.experts.{e}.{k}_proj.weight'
        with safe_open(CACHE4/lookup[name],framework='pt') as rd:return rd.get_tensor(name).bfloat16()
    keys,inv=(torch.arange(len(h))[:,None]*8+ids//(E//8)).flatten().unique(return_inverse=True)
    take=keys%8!=(keys//8)%8
    flat_shape=(len(h),ids.shape[1],D)
    y=torch.zeros(flat_shape,dtype=torch.bfloat16);yp=y.clone();pre=torch.zeros(flat_shape);folded=pre.clone();zs=torch.zeros(*ids.shape,rank)
    hx=h.float()@w['V'].float()
    exact_fold_rel=[]
    for e in range(E):
        i,j=torch.where(ids==e)
        if not len(i):continue
        x=h[i];G,U,Dn=[weight(e,k) for k in ('gate','up','down')]
        gg=x@G.T;uu=x@U.T;act=F.silu(gg)*uu;y[i,j]=act@Dn.T
        aug=x@torch.cat([G,U,w['V'].T],0).T
        fg,fu,fz=aug.split([len(G),len(U),rank],1);yp[i,j]=(F.silu(fg)*fu)@Dn.T
        zs[i,j]=fz.float();z=hx[i]@w['C'][e].float()
        pre[i,j]=z@w['U'].float()+w['b'][e].float()
        # The concatenation below is exact over reals before weighting. It skips two frozen BF16 roundings.
        unfolded=torch.cat([act.float(),z],1)@torch.cat([Dn.float(),-w['U'].T.float()],1).T
        folded[i,j]=unfolded-w['b'][e].float()
        av=act[:2].double();cv=z[:2].double();down=Dn.double();basis=w['U'].double()
        combined=torch.cat([av,cv],1)@torch.cat([down.T,-basis],0)
        exact_fold_rel.append(errors64(combined,av@down.T-cv@basis))
    def group(slots):
        return torch.zeros(len(keys),D).index_add_(0,inv,slots.flatten(0,1).float())[take]
    ygroup=group(y*g[...,None]).bfloat16().float()
    zgroup=group(pre*g.float()[...,None]);residual=ygroup-zgroup
    folded_residual=group(folded*g.float()[...,None])
    nominal=packs(ygroup,zgroup,keys[take],layer);approx=packs(folded_residual,torch.zeros_like(ygroup),keys[take],layer)
    hfirst=hx[:,None,:].expand_as(zs)
    observed=errors(y,data['raw'][:len(h)]);num_routed=ids.numel()
    # Isolate cost per expert. Padded output rows are already preinstalled outside timing.
    e=int(ids.flatten().bincount().argmax());islot,_=torch.where(ids==e);xs=h[islot].to(a.device)
    G,U,Dn=[weight(e,k).to(a.device) for k in ('gate','up','down')];V=w['V'].to(a.device)
    gu=torch.cat([G,U]);guv=torch.cat([gu,V.T]);v32=V.float()
    guv32=guv.float();um=w['U'].to(a.device).float()
    results=[]
    for n in (1,32,256):
        x=xs[torch.arange(n,device=a.device)%len(xs)].contiguous()
        act=(F.silu(x@G.T)*(x@U.T));z=(x.float()@v32)@w['C'][e].float().to(a.device)
        d32=Dn.float();dw=torch.cat([d32,-um.T],1)
        paths={'native_packed_gate_up':lambda:x@gu.T,
               'gate_up_plus_separate_fp32_z':lambda:(x@gu.T,x.float()@v32),
               'bf16_appended_gate_up_z':lambda:x@guv.T,
               'fp32_appended_gate_up_z':lambda:x.float()@guv32.T,
               'down_bf16_plus_separate_expansion':lambda:(act@Dn.T,z@um),
               'down_fp32_joint_residual':lambda:torch.cat([act.float(),z],1)@dw.T}
        results.append(dict(rows=n,timings=timed(paths,21,a.device)))
    out=dict(scope='Development one OLMoE layer. Independent one-expert synchronized wall times; tensor operations only, no network or model-level timing.',
        device=a.device,layer=layer,source_sha256=filehash(Path(__file__)),trace_sha256=filehash(capture),predictor_sha256=filehash(param),tokens=len(h),slots=num_routed,
        unique_remote_messages=int(take.sum()),width=D,intermediate=len(G),rank=rank,source_raw_vs_stored=observed,
        native_bf16_outputs_vs_appended=errors(yp,y),bf16_appended_latents_vs_fp32=errors(zs,hfirst),
        downfold_real_arithmetic_FP64_max_relative_RMS=max(exact_fold_rel),downfold_group_residual_vs_frozen=errors(folded_residual,residual),different_packet_rows=int(np.any(nominal!=approx,axis=1).sum()),
        differing_bytes=int((nominal!=approx).sum()),wire_bytes=nominal.size,
        preinstalled_appended_V_if_replicated_per_expert_B=E*D*rank*2,device_results=results)
    (HERE/f'{a.device}.json').write_text(json.dumps(out,indent=2)+'\n')
    print({k:v for k,v in out.items() if k!='device_results'})
if __name__=='__main__':main()

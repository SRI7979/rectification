"""Interleaved, causal high-rate return-path microbenchmarks on captured BF16 expert groups."""
import argparse
import json
import os
from pathlib import Path
import random

import numpy as np
import torch
from safetensors.torch import load_file

from adapter import register, shared, dist_runner as dist
from device_codec import HERE, ROOT, P5, MODES, Phase6Codec, Host6, build_id, sha
from wire4 import decode4

ARMS = {
    'p3_ordinary':'p3_ordinary', 'shared32_p3_stateless':'p3_stateless',
    'fit3_ordinary':'fit3_ordinary', 'shared32_fit3_single':'fit3_single',
    'fit4_ordinary':'fit4_ordinary', 'shared32_fit4_single':'fit4_single',
}
WORLD = 8
SEED = 61629
DURATIONS = ['sender_prediction_us','encode_feedback_us','owner_prediction_us','decode_combine_us','complete_device_us']

def frame(data, layer, n_experts):
    h, ids, g, raw = [data[f'{layer}/{key}'] for key in ('h','experts','gates','raw')]
    token = torch.arange(len(h));owners = ids.long()//(n_experts//WORLD)
    active,inv = (token[:,None]*WORLD+owners).flatten().unique(sorted=True,return_inverse=True)
    groups=torch.zeros(len(active),h.shape[-1]).index_add_(0,inv,(raw*g[:,:,None]).flatten(0,1).float()).bfloat16()
    home=token%WORLD
    local=torch.zeros_like(h);onsite=active%WORLD==active//WORLD%WORLD
    local[active[onsite]//WORLD]=groups[onsite]
    return dict(h=h,ids=ids,g=g,active=active,groups=groups,local=local,owners=owners)

def materialize(f, keys, n, start, model, layer, device):
    # Tile complete observed remote pair identities. Repeats get new token IDs preserving home.
    base=len(keys); which=torch.arange(n)%base;copies=torch.arange(n)//base
    take=keys[which];orig=take//WORLD;send=take%WORLD
    token=orig+copies*start
    unique,row=torch.unique(token,sorted=True,return_inverse=True)
    h=f['h'][unique%start]; mask=f['owners'][orig]==send[:,None]
    ids,g,_=shared.route_slots(f['ids'][orig],f['g'][orig],mask)
    pix=torch.full((len(unique),WORLD),-1,dtype=torch.int32)
    pix[row,send]=torch.arange(n,dtype=torch.int32)
    vals=f['groups'][torch.searchsorted(f['active'],take)]
    pars=load_file(str(shared.weight_path(model,layer)))
    buffers=dict(token=token.int(),sender=send.int(),home=(unique%WORLD).int(),row=row,
                 h=h,sent=h[row].clone(),ids=ids,g=g,y=vals,local=f['local'][unique%start],
                 pix=pix,slots=torch.arange(n,dtype=torch.int32))
    return {k:v.contiguous().to(device) for k,v in buffers.items()}|dict(
        p={k:v.to(device) for k,v in pars.items()},layer=layer)

def workload(width,n,dev):
    model={1024:'granite',2048:'olmoe'}[width]
    base=P5/'dist/fixtures'/model;meta=json.loads(base.with_suffix('.json').read_text())
    archive=base.with_suffix('.safetensors');assert sha(archive)==meta['capture_sha256']
    d=load_file(str(archive));E=32 if width==1024 else 64
    a,b=frame(d,0,E),frame(d,1,E)
    assert a['h'].shape==b['h'].shape and a['h'].shape[1]==width
    k=a['active'];k=k[(k%WORLD!=k//WORLD%WORLD)&torch.isin(k,b['active'])]
    assert len(k)>0
    stride=((len(a['h'])+WORLD-1)//WORLD)*WORLD
    fs=[materialize(f,k,n,stride,model,i,dev) for i,f in enumerate((a,b))]
    return fs,dict(model=model,capture_sha256=meta['capture_sha256'],layers=[0,1],intersecting_real_pairs=len(k),
                   measured_remote_records=n,unique_measured_homes=len(fs[1]['h']),
                   weights_sha256=[sha(shared.weight_path(model,i)) for i in (0,1)])

def predict(f,sender):
    if sender:return shared.prediction(f['sent'],f['ids'],f['g'],f['p'])
    return shared.prediction(f['h'],f['ids'],f['g'],f['p'],f['row'])

def send(c,f,sp,state):
    return c.encode(f['y'],f['token'],f['sender'],f['layer'],prediction=sp,state=state,slots=f['slots'])

def receive(c,f,wire,hp):
    return c.combine(wire,f['pix'],f['local'],prediction=hp,home_ids=f['home'])

def relative(a,b):
    return float((a.double()-b.double()).norm()/b.double().norm().clamp_min(1e-20))

def device_gate(fs,name,key,width,dev):
    """Same-width C++/CUDA against dense scalar packet/archive reference on *identical* operands."""
    c=(Phase6Codec if dev.type=='cuda' else Host6)(key,width,WORLD,dev)
    r=dist.CpuCodec(name,width,WORLD)
    n=len(fs[0]['slots']);st=c.state(n);ref=r.state(n)
    prev=[];stats=[]
    for repeat in range(2):
        st.reset();ref.reset()
        for j,f in enumerate(fs):
            sp=predict(f,True) if MODES[key].predictive else None
            hp=predict(f,False) if sp is not None else None
            cpu={k:(v.cpu() if torch.is_tensor(v) else v) for k,v in f.items()}
            w=send(c,f,sp,st);wg=send(r,cpu,sp.cpu() if sp is not None else None,ref)
            z=c.decode(w,prediction=torch.zeros_like(sp) if sp is not None else None)
            gold=decode4(wg.numpy(),r.arm,width,j)
            same=decode4(w.cpu().numpy(),r.arm,width,j)
            actual=receive(c,f,w,hp).cpu()
            comparator=receive(r,cpu,wg,hp.cpu() if hp is not None else None)
            assert bool(torch.isfinite(actual).all()), 'Nonfinite output after combine'
            assert torch.equal(w[:,:16].cpu(),wg[:,:16]), 'Packet header differs from reference'
            assert torch.allclose(z.cpu(),same,atol=2e-5,rtol=4e-5), 'Independent decode of emitted packet differs'
            # Apply inherited codec tolerance, and separately retain the stricter model/rank gate.
            dr=relative(z.cpu(),gold)
            hdiff=0.
            if st.arrays:
                q,s=st.arrays
                v=(q.cpu().float().view(n,-1,64)*s.cpu()[:,:,None].float()).flatten(1)
                hdiff=relative(v,ref.get(0,cpu['slots'].long()))
            if repeat==0:
                ref_output=comparator.float().abs()
                step=comparator.abs().nextafter(torch.full_like(comparator, float('inf'))).float()-ref_output
                tolerance=step.clamp_min(3e-7)+3e-6*ref_output.amax(dim=1,keepdim=True)
                bad=int(((actual.float()-comparator.float()).abs()>tolerance).sum())
                stats.append(dict(layer=j,bytes_different=int((w.cpu()!=wg).sum()),decoded_relative_rms=dr,
                    output_relative_rms=relative(actual.float(),comparator.float()),bank_relative_rms=hdiff,
                    output_elements=comparator.numel(),outside_model_tolerance=bad,compiled_codec_pass=dr<=.015 and hdiff<=.12,
                    strict_layer_pass=dr<=1e-3 and hdiff<=.12 and bad==0))
                prev.append((w.cpu().clone(),actual.clone()))
            else:assert torch.equal(w.cpu(),prev[j][0]) and torch.equal(actual,prev[j][1]), 'Independent reset changed wire or output'
    return stats

def screen(frames, candidates, width, device):
    results={}
    for name in candidates:
        try:
            results[name]=device_gate(frames,name,ARMS[name],width,device)
        except AssertionError as error:
            results[name]=[dict(strict_layer_pass=False,hard_failure=str(error))]
    return results

def bf16_projection(f,sender):
    """Explicit low-precision GEMMs, with gated term accumulation and biases in FP32."""
    h,e,g=f['sent'] if sender else f['h'],f['ids'],f['g'].float()
    p=f['p'];x=h@p['V']
    if not sender:x=x[f['row']]
    z=torch.zeros_like(x,dtype=torch.float32);bias=torch.zeros(len(e),h.shape[1],device=h.device)
    ix=e.argsort(dim=1,stable=True);es=e.gather(1,ix);gs=g.gather(1,ix)
    for j in range(e.shape[1]):
        bias+=p['b'][e[:,j]].float()*g[:,j,None]
        z+=torch.bmm(x[:,None,:],p['C'][es[:,j]]).squeeze(1).float()*gs[:,j,None]
    return bias+(z.bfloat16()@p['U']).float()

def precision(frames,arms,dev):
    """Observe numerical changes under permitted TF32 and explicit BF16 matmuls."""
    switch=torch.backends.cuda.matmul.allow_tf32
    sides=(True,False);records={}
    try:
        for policy in ('strict_fp32','permitted_tf32','explicit_bf16_gemm_fp32_gated_sum'):
            torch.backends.cuda.matmul.allow_tf32=policy=='permitted_tf32'
            fn=bf16_projection if policy.startswith('explicit_bf16') else predict
            pairs=[[fn(f,side) for side in sides] for f in frames]
            if policy=='strict_fp32':strict=pairs;reference={}
            record={}
            for name in arms:
                key=ARMS[name]
                if not MODES[key].predictive:continue
                width=frames[1]['h'].shape[1];c=Phase6Codec(key,width,WORLD,dev)
                state=c.state(len(frames[0]['y']))
                for f,(sp,hp) in zip(frames,pairs):
                    w=send(c,f,sp,state)
                    y=receive(c,f,w,hp)
                if policy=='strict_fp32':reference[name]=(w,y)
                rw,ry=reference[name]
                record[name]=dict(second_layer_bytes_different=int((w!=rw).sum()),
                                  combined_BF16_relative_rms=relative(y.float(),ry.float()))
            sp,hp=pairs[-1];sr,hr=strict[-1]
            records[policy]=dict(sender_relative_rms=relative(sp,sr),home_relative_rms=relative(hp,hr),
                      endpoint_max_abs=float((sp-hp).abs().max()),arms=record)
    finally:torch.backends.cuda.matmul.allow_tf32=switch
    return dict(records=records,torch_version=str(torch.__version__),
                environment={k:os.environ.get(k) for k in ('NVIDIA_TF32_OVERRIDE','TORCH_ALLOW_TF32_CUBLAS_OVERRIDE','CUBLAS_WORKSPACE_CONFIG')},
                scope='Second real captured layer with recurring pairs. TF32 permission or explicit BF16 operands. Instruction mix and end-to-end quality require independent measurement.')

def timed(c,f,do_predict,state):
    events=[torch.cuda.Event(enable_timing=True) for _ in range(5)]
    torch.cuda.synchronize();baseline=torch.cuda.memory_allocated();torch.cuda.reset_peak_memory_stats()
    events[0].record()
    sp=predict(f,True) if do_predict else None
    events[1].record();w=send(c,f,sp,state);events[2].record()
    hp=predict(f,False) if do_predict else None
    events[3].record();out=receive(c,f,w,hp);events[4].record()
    events[-1].synchronize()
    durations=[events[i].elapsed_time(events[i+1])*1e3 for i in range(4)]+[events[0].elapsed_time(events[-1])*1e3]
    return durations,torch.cuda.max_memory_allocated()-baseline,w.nbytes,out

def bench(fs,arms,n,width,dev,warm,reps):
    before,now=fs
    cond={}
    for name in arms:
        code=ARMS[name];spec=MODES[code];c=Phase6Codec(code,width,WORLD,dev)
        state=c.state(n); bank_bytes=state.nbytes
        snapshot=[]
        if spec.history:
            send(c,before,predict(before,True),state)
            snapshot=[x.clone() for x in state.arrays]
        for primed in ([False,True] if spec.history else [False]):
            cond[name,primed]=dict(codec=c,state=state,bank_bytes=bank_bytes,source=snapshot if primed else [],
                                  rows=[],peak=[],width=c.packet_bytes)
    rng=random.Random(SEED+width+n)
    for i in range(warm+reps):
        order=list(cond);rng.shuffle(order)
        for name,primed in order:
            d=cond[name,primed];st=d['state']
            if primed:
                for buf,src in zip(st.arrays,d['source']):buf.copy_(src)
            else:st.reset()
            ts,peak,wire,out=timed(d['codec'],now,MODES[ARMS[name]].predictive,st)
            assert wire==n*d['width']
            if i>=warm:d['rows'].append(ts);d['peak'].append(peak)
            del out
    rows=[]
    for (name,primed),d in cond.items():
        x=np.asarray(d['rows'])
        rows.append(dict(arm=name,ledger='revisited' if primed else ('cold' if MODES[ARMS[name]].history else 'stateless'),
                    wire_bytes=n*d['width'],packet_stride=d['width'],ledger_capacity_bytes=d['bank_bytes'],
                    peak_extra_torch_bytes=max(d['peak']),peak_extra_torch_samples=d['peak'],samples_us=x.tolist(),p50_us=np.median(x,axis=0).tolist(),
                    p95_us=np.percentile(x,95,axis=0).tolist()))
    return rows

@torch.inference_mode()
def main():
    p=argparse.ArgumentParser();mode=p.add_mutually_exclusive_group()
    mode.add_argument('--run',action='store_true');mode.add_argument('--host-check',action='store_true')
    p.add_argument('--device-gate',type=Path);p.add_argument('--rank-gate',type=Path,nargs='+')
    p.add_argument('--architectures',nargs='+',choices=['granite','olmoe'],default=['granite','olmoe'])
    p.add_argument('--candidate',choices=list(ARMS),nargs='+',default=list(ARMS))
    p.add_argument('--messages',nargs='+',type=int,default=[1,8,96,1024,4096])
    p.add_argument('--warmup',type=int,default=5);p.add_argument('--reps',type=int,default=25);p.add_argument('--tf32-probe',action='store_true')
    p.add_argument('--output',type=Path);a=p.parse_args();register();torch.set_num_threads(1)
    if a.warmup<1 or a.reps<2 or min(a.messages)<1 or max(a.messages)>65535:p.error('Unsupported count.')
    if not (a.run or a.host_check):
        print(json.dumps(dict(candidate=a.candidate,architectures=a.architectures,messages=a.messages,warmup=a.warmup,reps=a.reps,
             no_gpu_launch=True,scope='Cold and revisited isolated return paths; use --run on an existing gated GPU.'),indent=2));return
    if not a.output or a.output.exists():p.error('A new output file is required.')
    if a.run:
        if os.environ.get('TORCH_ALLOW_TF32_CUBLAS_OVERRIDE')=='1' or os.environ.get('NVIDIA_TF32_OVERRIDE')=='1':
            p.error('Disable forced TF32 overrides for the strict-FP32 timing cohort.')
        if not torch.cuda.is_available():p.error('Physical CUDA GPU required.')
        if not a.device_gate or not a.rank_gate:p.error('Supply the Phase 6 CUDA device and matching architecture rank gates.')
        dev=torch.device('cuda',torch.cuda.current_device());torch.backends.cuda.matmul.allow_tf32=False
        g=json.loads(a.device_gate.read_text());assert g['passed'] and g['source']==build_id() and g['backend']==str(dev)
        assert g['gpu']==torch.cuda.get_device_name(dev) and g['sm']==list(torch.cuda.get_device_capability(dev)) and g['torch']==str(torch.__version__)
        rg={};version=dist.software('nccl')
        for path in a.rank_gate:
            r=json.loads(path.read_text());assert r['passed'] and r['backend']=='nccl' and r['source_sha256']==version
            assert any(d['device']==g['gpu'] and d['capability']==g['sm'] for d in r['rank_devices'])
            rg[r['model']]=r
    else:dev=torch.device('cpu')
    results=[]
    for arch in a.architectures:
        width={'granite':1024,'olmoe':2048}[arch]
        if a.run and (arch not in rg or not set(a.candidate)<=set(rg[arch]['cases'])):
            p.error(f'A passing {arch} physical rank gate must list every requested candidate.')
        frames,desc=workload(width,2,dev)
        checks=screen(frames,a.candidate,width,dev)
        full,full_desc=workload(width,desc['intersecting_real_pairs'],dev)
        full_checks=screen(full,a.candidate,width,dev)
        del full
        eligible=[name for name in a.candidate if all(layer['strict_layer_pass'] for layer in [*checks[name],*full_checks[name]])]
        rejected=[name for name in a.candidate if name not in eligible]
        result=dict(architecture=arch,width=width,same_width_numerical_check=checks,fixture=desc,full_fixture=full_desc,
                    full_width_numerical_check=full_checks,
                    eligible=eligible,rejected=rejected,sweeps=[])
        if a.run and a.tf32_probe and any(MODES[ARMS[name]].predictive for name in eligible):
            sample,desc96=workload(width,96,dev)
            result['precision_probe']=dict(fixture=desc96,**precision(sample,eligible,dev))
            del sample
        del frames
        if a.run and eligible:
            for n in a.messages:
                fs,metadata=workload(width,n,dev)
                result['sweeps'].append(dict(workload=metadata,conditions=bench(fs,eligible,n,width,dev,a.warmup,a.reps)))
                del fs
        results.append(result)
    scope=('One physical GPU return path, captured recurring pairs tiled with fresh IDs, both redundant endpoint predictors, no network or expert GEMM.'
           if a.run else 'Host-translated CUDA kernels checked against CPU dense reference on captured recurring pairs; no accelerator or timings.')
    obj=dict(scope=scope,
             backend=str(dev),torch=str(torch.__version__),source=sha(__file__),components=build_id(),columns=DURATIONS,raw_units='microseconds',
             protocol=dict(seed=SEED,warmups=a.warmup,repeats=a.reps),results=results)
    if a.run:obj.update(device=torch.cuda.get_device_name(dev),device_gate=sha(a.device_gate),
                        physical_rank_gates=[sha(p) for p in a.rank_gate],allow_tf32_benchmark=False)
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()

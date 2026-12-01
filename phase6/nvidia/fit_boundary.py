"""Source-bound ordered FP32 fitted encoders. Reuse the frozen transport, history, and receiver."""
import argparse
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

import torch
import adapter
from adapter import shared,dist_runner
import device_codec as dc
import rate_bench as rate

HERE=dc.HERE
CANDIDATES={('shared32_ordered_'+k.removeprefix('shared32_') if k.startswith('shared32_') else 'ordered_'+k):v
            for k,v in rate.ARMS.items()}
BASE={name:next(k for k,v in rate.ARMS.items() if v==source_key) for name,source_key in CANDIDATES.items()}
BASE_SOURCE=dc.source
BASE_REGISTER=adapter.register

def digest():
    return {str(p.relative_to(dc.ROOT)):dc.sha(p) for p in
            (HERE/'fit_boundary.py',HERE/'fit_boundary.cuh',HERE/'rate_bench.py')}

def source(cfg):
    if cfg.symmetric or cfg.group not in (32,64) or cfg.rotation not in (0,128):
        raise ValueError('Ordered support covers fitted groups 32 and 64 only')
    text=BASE_SOURCE(cfg)
    start='template<int op> DEVICE float reduce_fit(float x,int lane,float* shared) {'
    rot='if(rotation)x=fwht(x*signs[ch],lane,shared);'
    assert text.count(start)==text.count(rot)==1
    return text.replace(start,(HERE/'fit_boundary.cuh').read_text()+'\n'+start+
        '\n    if(op==0)return ordered_fit_sum(x,lane,shared);').replace(rot,'if(rotation)x=ordered_rot128(x*signs[ch],lane,shared);')

def register():
    import cuda_codec
    BASE_REGISTER()
    base_ctor=cuda_codec.CudaCodec
    def codec(name,*args,**kwargs):
        if name not in CANDIDATES:return base_ctor(name,*args,**kwargs)
        gain=kwargs.pop('gain',None);assert gain is None
        with patch.object(dc,'source',source):
            return dc.Phase6Codec(CANDIDATES[name],*args,**kwargs)
    cuda_codec.CudaCodec=codec
    for new,old in BASE.items():shared.ARMS[new]=shared.ARMS[old]
    old_version=dist_runner.software
    dist_runner.software=lambda backend:old_version(backend)|digest()

def check_device_gate(gate,dev):
    g=json.loads(gate.read_text())
    assert g['passed'] and g['source']==dc.build_id() and g['backend']==str(dev)
    assert g['gpu']==torch.cuda.get_device_name(dev) and g['sm']==list(torch.cuda.get_device_capability(dev)) and g['torch']==str(torch.__version__)

def check(args):
    register();torch.set_num_threads(1)
    dev=dc.normalize_device(args.device)
    if dev.type=='cuda':
        if os.environ.get('TORCH_ALLOW_TF32_CUBLAS_OVERRIDE')=='1' or os.environ.get('NVIDIA_TF32_OVERRIDE')=='1':raise ValueError('Disable forced TF32 overrides for numerical gate')
        torch.cuda.set_device(dev);torch.backends.cuda.matmul.allow_tf32=False;check_device_gate(args.base_device_gate,dev)
    elif dev.type!='cpu':raise ValueError('Use host translation or a physical CUDA device')
    archs={}
    for arch in args.architectures:
        width={'olmoe':2048,'granite':1024}[arch]
        frames,meta=rate.workload(width,2,dev)
        full=meta['intersecting_real_pairs'];panels=[]
        for n in (2,full):
            if n==full:frames,meta=rate.workload(width,n,dev)
            with patch.object(dc,'source',source):
                stats=rate.screen(frames,list(rate.ARMS),width,dev)
            panels.append(dict(fixture=meta,candidates={new:stats[old] for new,old in BASE.items()}))
        eligible=[name for name in BASE if all(obs['strict_layer_pass'] and obs['bytes_different']==0
            for panel in panels for obs in panel['candidates'][name])]
        archs[arch]=dict(panels=panels,eligible=eligible,rejected=[k for k in BASE if k not in eligible])
        print(arch,'eligible',eligible,'rejected',archs[arch]['rejected'],flush=True)
    report=dict(source=digest(),original=dc.build_id(),backend=str(dev),torch=str(torch.__version__),architectures=archs,
        gpu=torch.cuda.get_device_name(dev) if dev.type=='cuda' else None,
        sm=list(torch.cuda.get_device_capability(dev)) if dev.type=='cuda' else None,
        base_device_gate=dc.sha(args.base_device_gate) if dev.type=='cuda' else None,
        acceptance='Both shape panels, per-layer strict decoded/output checks, same packet local decoding, reset, q8 tolerance and zero differing serialized bytes.')
    shared.save_json(args.output,report)

def target_gate(path,dev,arch,arms):
    g=json.loads(path.read_text())
    assert g['backend']==str(dev) and g['source']==digest() and g['original']==dc.build_id() and g['torch']==str(torch.__version__)
    assert g['gpu']==torch.cuda.get_device_name(dev) and g['sm']==list(torch.cuda.get_device_capability(dev))
    assert set(arms)<=set(g['architectures'][arch]['eligible'])
    return g

def rank_role(role):
    p=argparse.ArgumentParser(add_help=False);p.add_argument('--fit-device-gates',type=Path)
    v,rest=p.parse_known_args(sys.argv[2:])
    if role in ('rank','live') and 'nccl' in rest:
        if v.fit_device_gates is None:raise ValueError('Missing corrected physical device checks')
        dev=torch.device('cuda',int(os.environ['LOCAL_RANK']))
        arch=(json.loads((Path(rest[rest.index('--fixture')+1])/'manifest.json').read_text())['architecture']
              if role=='rank' else rest[rest.index('--architecture')+1])
        arms=[k for k in rest if k in BASE]
        if not arms:raise ValueError('Specify corrected --candidate names')
        gate=target_gate(v.fit_device_gates/f'gpu{dev.index}.json',dev,arch,arms)
        path=Path(rest[rest.index('--p6-device-gates')+1])/f'gpu{dev.index}.json'
        assert dc.sha(path)==gate['base_device_gate']
    adapter.register=register
    sys.argv=[sys.argv[0],'trace' if role=='rank' else role,*rest]
    adapter.main()

def bench(args):
    register();dev=torch.device('cuda',torch.cuda.current_device())
    if os.environ.get('TORCH_ALLOW_TF32_CUBLAS_OVERRIDE')=='1' or os.environ.get('NVIDIA_TF32_OVERRIDE')=='1':raise ValueError('Disable forced TF32 overrides for the timing cohort')
    torch.backends.cuda.matmul.allow_tf32=False
    target_gate(args.fit_device_gate,dev,args.architecture,args.candidate)
    gate=json.loads(args.rank_gate.read_text())
    assert gate['passed'] and gate['source_sha256']==dist_runner.software('nccl') and gate['backend']=='nccl' and gate['model']==args.architecture
    assert set(args.candidate)<=set(gate['cases'])
    assert any(d['device']==torch.cuda.get_device_name(dev) and d['capability']==list(torch.cuda.get_device_capability(dev)) for d in gate['rank_devices'])
    width=gate['H'];rows=[]
    with patch.object(dc,'source',source):
        for n in args.messages:
            fs,desc=rate.workload(width,n,dev)
            result=rate.bench(fs,[BASE[name] for name in args.candidate],n,width,dev,args.warmup,args.reps)
            for row in result:row['arm']=next(k for k in BASE if BASE[k]==row['arm'])
            rows.append(dict(workload=desc,conditions=result))
    shared.save_json(args.output,dict(source=digest(),device_gate=dc.sha(args.fit_device_gate),rank_gate=dc.sha(args.rank_gate),columns=rate.DURATIONS,
        architecture=args.architecture,width=width,warmups=args.warmup,repeats=args.reps,seed=rate.SEED,rows=rows,
        scope='One CUDA device; interleaved original and primed histories. Matched ordinary and predictive paths use the ordered encoder.'))

if __name__=='__main__':
    role=sys.argv[1] if len(sys.argv)>1 else ''
    if role in ('prepare','rank','verify','live'):rank_role(role)
    else:
        parser=argparse.ArgumentParser();sub=parser.add_subparsers(dest='role',required=True)
        ck=sub.add_parser('check');ck.add_argument('--device',default='cpu');ck.add_argument('--base-device-gate',type=Path)
        ck.add_argument('--architectures',nargs='+',choices=['olmoe','granite'],default=['granite','olmoe'])
        b=sub.add_parser('bench');b.add_argument('--rank-gate',type=Path,required=True);b.add_argument('--fit-device-gate',type=Path,required=True)
        b.add_argument('--architecture',choices=['olmoe','granite'],required=True);b.add_argument('--candidate',choices=list(BASE),nargs='+',required=True)
        b.add_argument('--messages',nargs='+',type=int,default=[1,8,96,1024,4096]);b.add_argument('--warmup',type=int,default=5);b.add_argument('--reps',type=int,default=25)
        for p in (ck,b):p.add_argument('--output',type=Path,required=True)
        args=parser.parse_args()
        if args.output.exists():parser.error('Use a new output path')
        if args.role=='check':check(args)
        elif args.role=='bench':
            if args.warmup<1 or args.reps<2 or min(args.messages)<1:parser.error('Invalid benchmark shape or sample count')
            bench(args)

"""Carry the pinned M4 scalar oracle's actual threshold-crossing operands to a CUDA host."""
import argparse
import json
from pathlib import Path
import platform
from unittest.mock import patch

import torch
from safetensors.torch import load_file, save_file

import repair as r

HERE=Path(__file__).resolve().parent
GOLD=HERE/'golden'
CASES={'olmoe':'shared32_p3_stateless','granite':'shared32_fit4_single'}
FIELDS=('token','sender','home','slots','pix','local','y')


@torch.inference_mode()
def build():
    if platform.system()!='Darwin' or platform.machine()!='arm64' or str(torch.__version__)!='2.7.1':
        raise RuntimeError('This golden generator requires the pinned M4-compatible CPU runtime.')
    probes=r.probe()
    assert all(x['different_by_vector_width']['4']==0 for x in probes.values())
    if GOLD.exists():raise FileExistsError(GOLD)
    GOLD.mkdir()
    report={}
    for arch,name in CASES.items():
        fs,metadata=r.recurrent.frames(arch,[2,3],None,torch.device('cpu'))
        width=fs[0]['y'].shape[1];n=len(fs[0]['y'])
        oracle=r.rate.dist.CpuCodec(name,width,r.rate.WORLD)
        state=oracle.state(n);state.reset();arrays={}
        for f in fs:
            sp=r.rate.predict(f,True);hp=r.rate.predict(f,False)
            w=r.rate.send(oracle,f,sp,state)
            dec=oracle.decode(w);out=r.rate.receive(oracle,f,w,hp)
            fields={k:f[k] for k in FIELDS}|dict(sp=sp,hp=hp,wire=w,decoded=dec,combined=out)
            if oracle.histories:fields['history']=state.get(0,f['slots'].long())
            # Actual endpoint operands travel separately even if their values coincide.
            arrays.update({f'{f["layer"]}/{k}':v.detach().cpu().clone().contiguous() for k,v in fields.items()})
        p=GOLD/f'{arch}.safetensors';save_file(arrays,str(p))
        report[arch]=dict(arm=name,width=width,metadata=metadata,tensors=len(arrays),file_sha256=r.dc.sha(p))
    doc=dict(scope='Frozen Apple CPU scalar codec outputs on the inherited disjoint threshold-crossing workload.',
             platform=platform.platform(),torch=str(torch.__version__),source=r.dc.sha(__file__),
             oracle_sources={str(f.relative_to(r.ROOT)):r.dc.sha(f) for f in (r.ROOT/'phase5/dist/dist_runner.py',
                    r.ROOT/'phase5/dist/shared.py',r.ROOT/'phase4/wire4.py',r.ROOT/'phase3/codec.py',r.ROOT/'phase3/offset.py',
                    r.dc.HERE/'recurrent_gate.py',r.dc.HERE/'rate_bench.py')},cases=report)
    (GOLD/'manifest.json').write_text(json.dumps(doc,indent=2)+'\n')


@torch.inference_mode()
def challenge(a):
    release=json.loads(a.wp1_decision.read_text())
    assert release['stop'] and release['outcome']=='FAIL' and release['freeze_sha256']==r.dc.sha(r.ROOT/'phase7/design/freeze.json')
    if a.output.exists():raise FileExistsError(a.output)
    dev=torch.device(a.device)
    if dev.type=='cuda':
        if dev.index is None or not a.device_gate:raise ValueError('Pass the actual device ordinal and its Phase 6 gate')
        torch.cuda.set_device(dev);torch.backends.cuda.matmul.allow_tf32=False
        r.ordered.check_device_gate(a.device_gate,dev)
    elif dev.type!='cpu':raise ValueError('Unsupported device')
    man=json.loads((GOLD/'manifest.json').read_text());checks={}
    assert man['source']==r.dc.sha(__file__) and all(r.dc.sha(r.ROOT/k)==v for k,v in man['oracle_sources'].items())
    for arch,entry in man['cases'].items():
        p=GOLD/f'{arch}.safetensors';assert r.dc.sha(p)==entry['file_sha256']
        arr=load_file(str(p));width=entry['width'];key=r.rate.ARMS[entry['arm']]
        with patch.object(r.dc,'source',r.source):
            c=(r.dc.Phase6Codec if dev.type=='cuda' else r.dc.Host6)(key,width,r.rate.WORLD,dev)
        n=entry['metadata']['tested_pairs'];s=c.state(n);record=[];prev={}
        for rep in (0,1):
            s.reset()
            for l in entry['metadata']['layers']:
                item={k.split('/')[1]:v for k,v in arr.items() if k.startswith(f'{l}/')}
                f={k:item[k].to(dev) for k in FIELDS}|dict(layer=l)
                sp=item['sp'].to(dev);hp=item['hp'].to(dev)
                wire=r.rate.send(c,f,sp,s);z=c.decode(wire,prediction=torch.zeros_like(sp)).cpu()
                out=r.rate.receive(c,f,wire,hp).cpu();wire=wire.cpu()
                if rep:
                    assert torch.equal(prev[l][0],wire) and torch.equal(prev[l][1],out)
                    continue
                prev[l]=(wire.clone(),out.clone())
                bf=item['combined'];base=bf.float().abs()
                step=bf.abs().nextafter(torch.full_like(bf,float('inf'))).float()-base
                tol=step.clamp_min(3e-7)+3e-6*base.amax(dim=1,keepdim=True)
                bad=int(((out.float()-bf.float()).abs()>tol).sum());different=int((wire!=item['wire']).sum())
                decoded=r.rate.relative(z,item['decoded'])
                bank=0.
                if s.arrays:
                    q,scale=s.arrays
                    current=(q.cpu().float().reshape(n,-1,64)*scale.cpu()[:,:,None].float()).flatten(1)
                    bank=r.rate.relative(current,item['history'])
                faithful=torch.allclose(z,item['decoded'],atol=2e-5,rtol=4e-5)
                result=dict(layer=l,wire_differences=different,output_outside_model_tolerance=bad,decoded_relative_rms=decoded,
                            bank_relative_rms=bank,same_golden_packet_decode=faithful,passed=different==0 and faithful and
                            torch.isfinite(out).all().item() and bad==0 and decoded<=.001 and bank<=.12)
                record.append(result)
        checks[arch]=record
    obj=dict(source=r.sources(),challenge_sha256=r.dc.sha(__file__),golden_manifest_sha256=r.dc.sha(GOLD/'manifest.json'),
             wp1_decision_sha256=r.dc.sha(a.wp1_decision),torch=str(torch.__version__),device=str(dev),
             device_uuid=str(torch.cuda.get_device_properties(dev).uuid) if dev.type=='cuda' else None,
             device_gate_sha256=r.dc.sha(a.device_gate) if dev.type=='cuda' else None,results=checks,
             passed=all(x['passed'] for rows in checks.values() for x in rows))
    a.output.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();subs=p.add_subparsers(required=True,dest='cmd')
    subs.add_parser('build')
    v=subs.add_parser('check');v.add_argument('--device',required=True);v.add_argument('--device-gate',type=Path)
    v.add_argument('--wp1-decision',type=Path,required=True);v.add_argument('--output',type=Path,required=True)
    a=p.parse_args();r.setup();torch.set_num_threads(1)
    build() if a.cmd=='build' else challenge(a)

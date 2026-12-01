"""Reproduce the supplementary clipping probe and paired development tables. No model forwards."""
import argparse
from collections import defaultdict
from itertools import product
import json
import os
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent


def trace_probe(trace_file):
    import torch
    from codec import Arm, decode, levels, packed, packet, rotate, scale_decode, scale_encode
    from calibrate import messages
    torch.set_num_threads(1)
    trace = torch.load(trace_file,weights_only=True)
    train, test = messages(trace)
    # One a-priori coarse one-dimensional sweep for a fixed codec/rotation.
    arm = Arm(bits=2, group=32, rot=-32)
    factors = [.75,.85,.90,.95,1.,1.05,1.10]
    def paired_curve(y,factors):
        true = rotate(y, arm.rot).reshape(len(y),-1,arm.group)
        rms = true.square().mean(-1,True).sqrt()
        cb = levels(arm)
        cuts = (cb[1:]+cb[:-1])*.5
        rows = torch.arange(len(y))
        wire = packet(y,arm,rows,rows%7,0)
        payload = y.shape[1]*arm.bits//8
        result={}
        for factor in factors:
            meta=scale_encode(rms*factor,"f16")
            s=scale_decode(meta,"f16",true.shape[1]).clamp_min(1.e-20)
            codes=torch.bucketize((true/s).contiguous(),cuts).byte().reshape_as(y)
            wire[:,16:16+payload]=packed(codes.numpy(),arm.bits)
            wire[:,16+payload:]=meta
            dequantized=decode(wire,arm,y.shape[1])
            result[factor]=float((dequantized-y).square().sum()/y.square().sum())
        return result
    fit = paired_curve(train,factors)
    selected = min(fit,key=fit.get)
    observed = paired_curve(test,list(dict.fromkeys([selected,.9,1.])))
    # Quantify the layer weights implicit in flattening SSE over the window.
    one_prefix={k:v[:,12:] for k,v in trace.items() if k in ("ids","values")}
    e=[]
    regional={}
    arms=dict(affine_identity=Arm(codec="affine"),affine_signed32=Arm(codec="affine",rot=32),
              lloyd16_identity=Arm(group=16,fit="ls"),lloyd16_fixed32=Arm(group=16,fit="ls",rot=-32))
    for layer in range(16):
        values,ids=one_prefix["values"][layer],one_prefix["ids"][layer].long()
        tokens=trace["tokens"][12:]
        s=ids//8
        keys=tokens[:,None]*8+s
        active,inv=keys.flatten().unique(sorted=True,return_inverse=True)
        vec=torch.zeros(len(active),2048).index_add_(0,inv,values.flatten(0,1).float()).bfloat16().float()
        remote=active%8!=(active//8)%8
        real=vec[remote]
        energy=float(real.double().square().sum())
        e.append(energy)
        for key,a in arms.items():
            row=(active[remote]//8)
            wire=packet(real,a,row,active[remote]%8,layer)
            dx=decode(wire,a,2048).double()-real.double()
            grouped=torch.zeros(96,2048,dtype=torch.float64).index_add_(0,row,dx)
            regional.setdefault(key,[]).append(dict(packet_error=float(dx.square().sum()),
                                                    pooled_error=float(grouped.square().sum()),energy=energy))
    report=dict(train_sse=fit,selected_factor=selected,test_sse=observed,
                final_layer_share=e[-1]/sum(e),last_four_layers_share=sum(e[-4:])/sum(e))
    reweighted={}
    for k,layers in regional.items():
        ratio=[x['packet_error']/x['energy'] for x in layers]
        reweighted[k]=dict(equal_layer_sse=sum(ratio)/len(ratio),
                           first_four_equal_sse=sum(ratio[:4])/4,
                           squared_combine_error_per_message_energy=sum(x['pooled_error'] for x in layers)/sum(e),
                           each_layer_sse=ratio)
    report['layer_weight_probe']=reweighted
    calibration=Path(os.environ["RECT_RUN"])/"offset_trace.json"
    if calibration.exists():
        ref=json.loads(calibration.read_text())
        controls=[]
        for b,g in [(2,32),(3,64)]:
            ranked=[r for r in ref if r["arm"]["bits"]==b and r["arm"]["rot"]]
            winner=Arm(**min(ranked,key=lambda x:x["relative_sse"])["arm"])
            controls.extend([Arm(bits=b,group=g,codec="offset"),winner])
        controls.extend([Arm(bits=3,codec="sym"),Arm(bits=3,group=64,codec="affine")])
        idx=torch.arange(len(test))
        challenge=[]
        for a in controls:
            wire=packet(test,a,idx,idx%7,0)
            err=decode(wire,a,2048)-test
            challenge.append(dict(bits=a.bits,group=a.group,rot=a.rot,codec=a.codec,
                                  relative_sse=float(err.square().sum()/test.square().sum()),packet=wire.shape[1]))
        report["challenge_held_aside_prefix"]=challenge
    print(json.dumps(report,indent=2))


def measures(items):
    n=sum(r['tokens'] for r in items)
    return dict(nll=sum(r['nll_sum'] for r in items)/n,
        kib=sum(sum(r['layers']['encoded_bytes']) for r in items if 'layers' in r)/1024/n,
        route=sum(r['route_changed'] for r in items)/sum(r['route_total'] for r in items))


def contrasts(left,right):
    assert [(r['tokens'],r['id']) for r in left]==[(r['tokens'],r['id']) for r in right]
    d=np.asarray([r['nll_sum']-s['nll_sum'] for r,s in zip(left,right)])
    n=np.asarray([r['tokens'] for r in left])
    indices=np.array(list(product(range(len(d)),repeat=len(d))))
    boot=d[indices].sum(1)/n[indices].sum(1)
    ci=np.quantile(boot,[.025,.975])
    return f'{d.sum()/n.sum():+.5f} [{ci[0]:+.5f}, {ci[1]:+.5f}]'


def screen_report(stage,base):
    plan=json.loads((base/(stage+'_plan.json')).read_text())
    table=defaultdict(dict)
    for f in (base/stage).glob('*.json'):
        result=json.loads(f.read_text())
        a=result['arm']
        if a['bits'] and not a['spatial']:
            key=tuple(a[name] for name in ('bits','codec','group','rot'))
            table[key][a['method']]=result['items']
    expected=sum(1 for a in plan['arms'] if a['bits'] and not a['spatial'])
    loaded=sum(len(x) for x in table.values())
    if loaded!=expected:
        raise SystemExit(f'{loaded}/{expected} planned quantized non-spatial arms are available')
    print('| Bits | Codec | Group | Transform | Ordinary NLL | CR NLL | Echo NLL | CR − ordinary NLL [95%] | Return KiB/target, ordinary / CR |')
    print('|---:|---|---:|---|---:|---:|---:|---|---|')
    for (bits,c,g,r),methods in sorted(table.items()):
        ms={k:measures(v) for k,v in methods.items()}
        transform='Identity' if not r else ('Fixed H'+str(-r) if r<0 else 'Signed H'+str(r))
        dc=contrasts(methods['rect'],methods['plain']) if 'rect' in methods else '—'
        ns=[f"{ms[k]['nll']:.5f}" if k in ms else '—' for k in ('plain','rect','echo')]
        cost=' / '.join(f"{ms[k]['kib']:.2f}" if k in ms else '—' for k in ('plain','rect'))
        print('| '+' | '.join(map(str,[bits,c,g,transform,*ns,dc,cost]))+' |')
    if stage=='challenge':
        for row in json.loads((base/'offset_trace.json').read_text()):
            print(row['arm']['bits'],row['arm']['rot'],row['packet'],row['relative_sse'])
        return
    print('Affine matched rotation contrasts')
    affine0=table[(2,'affine',32,0)]
    affineh=table[(2,'affine',32,32)]
    for k in ('plain','rect','echo'):
        print(k,contrasts(affineh[k],affine0[k]))
    for r,methods in [(0,affine0),(32,affineh)]:
        print(r,'CR − Echo',contrasts(methods['rect'],methods['echo']))
    for key,methods in table.items():
        if key[1]=='lloyd' and 'echo' in methods:
            print(key,'CR − Echo',contrasts(methods['rect'],methods['echo']))


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('part',choices=['trace','screen','challenge'])
    p.add_argument('--run',type=Path,default=Path(os.environ.get('RECT_RUN',HERE/'results')))
    p.add_argument('--trace',type=Path,default=HERE/'temporal_results/trace.pt')
    args=p.parse_args()
    if args.part=='trace':
        os.environ['RECT_RUN']=str(args.run)
        trace_probe(args.trace)
    else:
        screen_report(args.part,args.run)

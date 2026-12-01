"""Localize residual errors only for cases rejected by the complete Phase 7 host screen."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch

import torch

import repair as r

HERE=Path(__file__).resolve().parent


def field(col,width,spec):
    start=16+width*spec.bits//8
    if col<16:return ('header',None)
    if col<start:return ('packed_codes',((col-16)*8//spec.bits)//spec.group)
    g=(col-start)//2
    return ('slope' if g<width//spec.group else 'intercept',g%(width//spec.group))


@torch.inference_mode()
def detail(arch,panel_index,arm):
    dev=torch.device('cpu');spec=r.dc.MODES[r.rate.ARMS[arm]]
    if panel_index==3:frames,meta=r.late_panel(arch,dev)
    else:
        layers,limit=([0,1],2) if panel_index==0 else (([0,1],None) if panel_index==1 else ([2,3],None))
        frames,meta=r.recurrent.frames(arch,layers,limit,dev)
    n=len(frames[0]['token']);width=frames[0]['y'].shape[1];gold=r.rate.dist.CpuCodec(arm,width,8)
    with patch.object(r.dc,'source',r.source):compiled=r.dc.Host6(r.rate.ARMS[arm],width,8,dev)
    ref=gold.state(n);bank=compiled.state(n);ref.reset();bank.reset();out=[]
    for f in frames:
        sp=r.rate.predict(f,True) if spec.predictive else None
        hp=r.rate.predict(f,False) if spec.predictive else None
        if bank.arrays:
            q,s=bank.arrays;prebank=(q.float().view(n,-1,64)*s.float()[:,:,None]).flatten(1)
            goldbank=ref.get(0,f['slots'].long());hist_changed=(goldbank!=prebank).sum(1)
        else:hist_changed=torch.zeros(n,dtype=torch.int64)
        w=r.rate.send(compiled,f,sp,bank);gw=r.rate.send(gold,f,sp,ref)
        y=r.rate.receive(compiled,f,w,hp);gy=r.rate.receive(gold,f,gw,hp)
        same=r.rate.receive(gold,f,w,hp)
        magnitude=gy.float().abs()
        delta=(gy.abs().nextafter(torch.full_like(gy,float('inf'))).float()-magnitude).clamp_min(3e-7)
        tol=delta+3e-6*magnitude.amax(dim=1,keepdim=True)
        bankrows=torch.where(hist_changed>0)[0]
        wire=torch.nonzero(w!=gw);bad=torch.nonzero((y.float()-gy.float()).abs()>tol)
        rec=dict(layer=f['layer'],wire_differences=len(wire),outside_model_tolerance=len(bad),
                 first_wire_differences=[],first_bad_outputs=[],nonidentical_prestate_rows=len(bankrows),
                 cpu_replay_same_wire_different_combined_coordinates=int((same!=y).sum()))
        for i,c in wire[:32].tolist():
            kind,g=field(c,width,spec)
            rec['first_wire_differences'].append(dict(token=int(f['token'][i]),sender=int(f['sender'][i]),row=i,byte=c,
                    field=kind,group=g,emitted=int(w[i,c]),reference=int(gw[i,c]),distinct_input_history_coordinates=int(hist_changed[i])))
        for i,c in bad[:32].tolist():
            rec['first_bad_outputs'].append(dict(home_row=i,channel=c,emitted=float(y[i,c]),reference=float(gy[i,c]),
                    cpu_replay_on_emitted_packet=float(same[i,c]),coordinate_tolerance=float(tol[i,c])))
        out.append(rec)
    return dict(fixture=meta,rows=out)


def main():
    p=argparse.ArgumentParser();p.add_argument('--screen',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    report=json.loads(a.screen.read_text());assert report['backend']=='cpu' and report['source']==r.sources()
    r.setup();torch.set_num_threads(1);rows={}
    for arch,c in report['results'].items():
        obs=[]
        for i,case in enumerate(c['panels']):
            for name,results in case['arms'].items():
                if all(row['strict_layer_pass'] and row['bytes_different']==0 for row in results):continue
                obs.append(dict(arm=name,panel=i,detail=detail(arch,i,name)))
        rows[arch]=obs
    with a.output.open('x') as f:json.dump(dict(source=r.dc.sha(__file__),screen=r.dc.sha(a.screen),remaining=rows),f,indent=2);f.write('\n')


if __name__=='__main__':main()

"""Interchange the pre-revisit q8 states to identify the cause of each remaining packet mismatch."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch

import torch

import repair as r

HERE=Path(__file__).resolve().parent


def trace(case,arch):
    dev=torch.device('cpu');arm=case['arm'];key=r.rate.ARMS[arm];spec=r.dc.MODES[key]
    assert spec.rotation==128 and spec.history==1 and spec.beta==0
    if case['panel']==3:fs,_=r.late_panel(arch,dev)
    else:fs,_=r.recurrent.frames(arch,case['detail']['fixture']['layers'],None,dev)
    a,b=fs;n,d=a['y'].shape
    with patch.object(r.dc,'source',r.source):c=r.dc.Host6(key,d,8,dev)
    gold=r.rate.dist.CpuCodec(arm,d,8);dc=c.state(n);rf=gold.state(n)
    def pred(f):return r.rate.predict(f,True) if spec.predictive else None
    p=pred(a);u=a['y'].float()-(p if p is not None else 0)
    def encode(codec,st):
        return codec.encode(a['y'],a['token'],a['sender'],a['layer'],prediction=p,state=st,slots=a['slots'],return_local=True)
    wire,local=encode(c,dc);wg,reference=encode(gold,rf);assert torch.equal(wire,wg)
    # The two suppliers quantize the same physically identical first packet. Hold the bank
    # representation constant and substitute just the sender's locally decoded float return.
    rebuilt=gold.state(n);rebuilt.put(0,a['slots'].long(),u-local)
    q,s=[v.clone() for v in dc.arrays];qg,sg=rf.codes[0].clone(),rf.scales[0].clone()
    code_disagreement=int((q!=qg).sum());scale_disagreement=int((s!=sg).sum())
    decoded_state_exact=torch.equal(rebuilt.codes[0],q) and torch.equal(rebuilt.scales[0],s)
    denom=lambda sc:sc.float().repeat_interleave(64,dim=1).masked_fill(sc.float().repeat_interleave(64,dim=1)==0,1)
    xc=(u-local)/denom(s);xr=(u-reference)/denom(sg)
    examples=[]
    for i,j in torch.nonzero(q!=qg)[:8].tolist():
        examples.append(dict(token=int(a['token'][i]),sender=int(a['sender'][i]),channel=j,
                             device_code=int(q[i,j]),reference_code=int(qg[i,j]),
                             compiled_normalized_residual=float(xc[i,j]),reference_normalized_residual=float(xr[i,j])))
    pb=pred(b);native_compiled=r.rate.send(c,b,pb,dc);native_reference=r.rate.send(gold,b,pb,rf)
    dc.arrays[0].copy_(qg);dc.arrays[1].copy_(sg);rf.codes[0].copy_(q);rf.scales[0].copy_(s)
    at_reference_history=r.rate.send(c,b,pb,dc);at_compiled_history=r.rate.send(gold,b,pb,rf)
    return dict(arm=arm,layers=[a['layer'],b['layer']],identical_first_packets=True,local_decode_distinct_coordinates=int((local!=reference).sum()),
            q8_codes_different_before_revisit=code_disagreement,q8_scales_different_before_revisit=scale_disagreement,
            compiled_bank_reproduced_by_reference_q8_using_compiled_local_decode=decoded_state_exact,first_divergent_q8_codes=examples,
            natural_revisit_wire_differences=int((native_compiled!=native_reference).sum()),
            compiled_with_reference_history_vs_reference_wire_differences=int((at_reference_history!=native_reference).sum()),
            reference_with_compiled_history_vs_compiled_wire_differences=int((at_compiled_history!=native_compiled).sum()))


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    q=HERE/'remaining.json';cases=json.loads(q.read_text());assert cases['screen']==r.dc.sha(HERE/'host.json')
    r.setup();torch.set_num_threads(1)
    out={m:[trace(c,m) for c in data] for m,data in cases['remaining'].items()}
    with a.output.open('x') as f:json.dump(dict(source=r.dc.sha(__file__),remaining_sha256=r.dc.sha(q),cases=out),f,indent=2,allow_nan=False);f.write('\n')


if __name__=='__main__':main()

"""Independent packet arithmetic, decoder and external checkpoint checks (no model scoring)."""
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch

from run import HERE, ROOT, sha, write
from packets import FORMATS, encode, decode

LEVELS = np.array([0., .5, 1., 1.5, 2., 3., 4., 6.], np.float32)


def positive_e4m3fn(code):
    exponent, mantissa = divmod(code, 8)
    if exponent == 0:
        return np.float32(mantissa * 2.**-9)
    return np.float32((1. + mantissa/8.) * 2.**(exponent-7))


def nearest(value, grid):
    dist = np.abs(grid-value)
    ties = np.flatnonzero(dist == dist.min())
    return next((int(i) for i in ties if i%2==0), int(ties[0]))


def scalar_packet(row, kind):
    group = 16 if kind == "nv4" else 32
    extra = bytearray()
    codes = []
    outputs = []
    scale_bytes = bytearray()
    if kind == "nv4":
        gs = np.float32(np.max(np.abs(row))/np.float32(2688.)) or np.float32(1.)
        extra += gs.tobytes()
        scale_grid = np.array([positive_e4m3fn(i) for i in range(127)])
    for i in range(0, len(row), group):
        block = row[i:i+group]
        mag = max(np.abs(block))
        if kind == "nv4":
            c = nearest((mag/np.float32(6.))/gs, scale_grid)
            scale_bytes.append(c)
            scale = scale_grid[c]*gs
        elif kind == "mx4":
            e = max(-127, min(127, math.floor(math.log2(mag))-2)) if mag else 0
            scale_bytes.append(e+127)
            scale = np.float32(2.**e)
        elif kind == "int4":
            h = np.float16(mag/np.float32(7.))
            scale_bytes.extend(h.tobytes())
            scale = np.float32(h)
        for val in block:
            z = val/scale if scale else np.float32(0.)
            if kind == "int4":
                q = min(7, max(-7, round(float(z))))
                code = q%16
            else:
                j = nearest(abs(z), LEVELS)
                q = -LEVELS[j] if np.signbit(z) else LEVELS[j]
                code = j+8*int(np.signbit(z))
            codes.append(code)
            outputs.append(q*scale)
    blob = bytes(lo | hi<<4 for lo,hi in zip(codes[::2],codes[1::2]))
    return blob+scale_bytes+extra, torch.tensor(np.array(outputs, dtype='f4')).bfloat16()


def packets():
    torch.manual_seed(802018)
    x = torch.randn(8, 256).bfloat16()
    x[0] = 0
    x[1, :64] = 0
    ties = [0., -.0, .25, -.25, .75, 1.25, 1.75, 2.5, 3.5, 5., -5., 6., 2., 1., .5, 4.]
    x[2] = torch.tensor(ties, dtype=x.dtype).repeat(16)
    x[3, :64] = torch.tensor([-.00001,.00001], dtype=x.dtype).repeat(32)
    x[4, ::16] = 888.
    idx = torch.arange(len(x)); peer = (idx+1)%8
    expert = torch.stack((peer*8,peer*8+1),1)
    gate = torch.rand(len(x),2).bfloat16()
    reverse = list(reversed(range(len(x))))
    records = {}
    for kind in FORMATS:
        expect = [scalar_packet(row,kind) for row in x.float().numpy()]
        for returning in (False,True):
            ids, gw = (expert[:,:0],gate[:,:0]) if returning else (expert,gate)
            wire = encode(x,ids,gw,gw[:,:0],idx,peer,11,kind,returning)
            head = 16+3*gw.shape[1]
            for i,(payload,_) in enumerate(expect):
                assert wire[i,head:].tobytes()==payload,(kind,i)
            t,s,actual,e,g,z = decode(wire[reverse],11,x.shape[1],64,returning)
            assert torch.equal(t,idx[reverse]) and torch.equal(s,peer[reverse])
            assert torch.equal(actual,torch.stack([expect[i][1] for i in reverse]))
            assert torch.equal(e,ids[reverse]) and torch.equal(g,gw[reverse]) and z.shape==(len(x),0)
            bad = []
            for offset in (4,8,9,11,12,14):
                modified = wire.copy()
                modified[0,offset] = 255
                bad.append(modified)
            if not returning:
                modified = wire.copy()
                modified[0,16] = 61
                bad.append(modified)
            for corrupt in [wire[:,:-1], *bad]:
                try:
                    decode(corrupt,11,x.shape[1],64,returning)
                except (ValueError, KeyError):
                    continue
                raise ValueError("Malformed packet accepted")
            records[(kind+"_"+"return") if returning else kind+"_dispatch"] = {
                "rows":len(x), "width":x.shape[1], "pitch":wire.shape[1],
                "scalar_payload_matches":len(x),"scalar_decodes_match":len(x),
                "invalid_packets_rejected":1+len(bad),"sha256":hashlib.sha256(wire.tobytes()).hexdigest()}
    return records


def metrics_and_state():
    from live import metrics,prior
    torch.manual_seed(800994)
    checked=[]
    for n in (255,256,257,511,512,2047):
        values=torch.randn(n,18).bfloat16()
        altered=values.clone()
        altered[::7,::4]+=0.25
        rt=torch.argsort(torch.rand(3,n+1,11),dim=-1)[:,:,:8].byte()
        other=rt.clone()
        other[:,::9,0]=(other[:,::9,0]+3)%11
        labels=torch.randint(18,(n,))
        expected=prior.metric(altered,other,values,rt,labels)
        seen=metrics(altered,other,values,rt,labels)
        assert set(seen)==set(expected)
        for k,v in expected.items():
            assert math.isclose(seen[k],v,rel_tol=1e-13,abs_tol=1e-12),(k,seen[k],v)
        assert seen["tokens"]==n and seen["routes"]==3*(n+1)
        checked.append(n)
    tokens,ranks,width=32,8,128
    keys=torch.tensor([t*ranks+s for t in range(tokens) for s in range(ranks) if s!=t%ranks])
    first=prior.side.Store("q8",tokens,ranks,width)
    second=prior.side.Store("q8",tokens,ranks,width)
    positions=first.positions(keys)
    assert positions.tolist()==list(range(tokens*(ranks-1)))
    updates=keys[::2].flip(0)
    vectors=torch.randn(len(updates),width)
    reconstructed=first.put(updates,vectors)
    assert torch.equal(reconstructed,first.get(updates))
    assert torch.count_nonzero(first.get(keys[1::2]))==0
    assert torch.count_nonzero(second.get(keys))==0
    assert first.nbytes==tokens*(ranks-1)*(width+2*(width//64))
    return {"logit_and_route_targets":checked,"metric_relative_tolerance":1e-13,
            "remote_keys_exhaustive":len(keys),"unmodified_keys":len(keys)//2,
            "distinct_forward_store_zero_after_other_write":True,"q8_allocated_bytes":first.nbytes}


if __name__=="__main__":
    if sys.argv[1:]==["--checkpoints"]:
        sys.path.insert(0,str(ROOT/"phase6/quality"))
        from checkpoints import verify
        cache = Path.home()/"Library/Caches"
        results = {m:verify(m,cache/f) for m,f in (("olmoe","errorledger-olmoe"),("granite","rectification-granite-1b"))}
        assert results == json.loads((ROOT/"phase6/quality/results/checkpoints.json").read_text())
        p = HERE/"checks/checkpoints.json"
    elif sys.argv[1:]==["--metrics"]:
        torch.set_num_threads(1)
        results=metrics_and_state()
        p=HERE/"checks/metrics.json"
    elif not sys.argv[1:]:
        torch.set_num_threads(1)
        results = {"checks":packets(), "source":sha(HERE/"packets.py")}
        p = HERE/"checks/wires.json"
    else:
        raise SystemExit("Use --checkpoints to verify external checkpoint hashes")
    if p.exists():
        assert results==json.loads(p.read_text()),"Prior independent verification differs"
    else:
        write(p,results)
    print(p)

"""Live-routing development probes on untouched-by-temporal-screen WikiText validation prefixes.

All output filenames include their mode. Each forward starts a fresh state.
"""
import argparse
import collections
import hashlib
import json
import math
import os
from pathlib import Path
from time import perf_counter
import torch

from temporal_capture import inputs, seed_model, instrument, HERE
from temporal_core import codec, feedback, grouped
from method import Store
from codec import Arm as PacketArm, packet, decode

ARMS = ("native", "grouped", "ordinary", "constant", "age", "gain52", "impulse", "later4",
        "cancel1", "cancel4", "cancel8")


class Live:
    def __init__(self, name, ranks=32):
        self.name, self.ranks = name, ranks
        self.mode = "native" if name == "native" else "study"
        self.ids = []
        self.hist = collections.Counter()
        self.layers = []
        self.store = self.stamps = self.last = self.diagnostic_energy = self.impulse = None
        self.state_bytes = self.sends = 0
        self.seconds = 0.
        self.logical_bytes = 0
        self.wire_bytes = 0
        self.packets = {bits:PacketArm(bits=bits,codec="affine",ranks=ranks) for bits in (0,2)}

    def wire(self,x,bits,rows,send,layer):
        a = self.packets[bits]
        chunks=[]
        for i in range(0,len(x),128):
            s=slice(i,i+128)
            buf=packet(x[s],a,rows[s],send[s],layer)
            self.wire_bytes += buf.nbytes
            chunks.append(decode(buf,a,x.shape[-1]))
        return torch.cat(chunks) if chunks else x

    def record(self, weights, ids):
        self.ids.append(ids.to(torch.uint8))

    def combine(self, values, ids, num_experts):
        assert num_experts == 64
        layer = len(self.ids) - 1
        nt, _, h = values.shape
        rows, owners, groups, remote = grouped(values, ids, self.ranks, torch.arange(nt))
        rrows, send = rows[remote], owners[remote]
        keys = rrows*self.ranks+send
        if self.last is None:
            self.last = torch.full((nt*self.ranks,), -1)
            self.diagnostic_energy = torch.zeros(nt*self.ranks)
        prior = self.last[keys]
        age = layer-prior
        self.hist.update(age[prior>=0].tolist())
        self.last[keys] = layer
        y = groups[remote]
        encoded = self.name in ("ordinary","constant","age","gain52")
        if encoded:
            t = perf_counter()
            if self.name == "ordinary":
                q = self.wire(y,2,rrows,send,layer)
            else:
                if self.store is None:
                    self.store = Store("bf16",nt,self.ranks,h)
                    if self.name == "age":
                        self.stamps = torch.full((nt*(self.ranks-1),),-1,dtype=torch.int8)
                self.state_bytes = self.store.nbytes
                gain = .52 if self.name=="gain52" else .75
                if self.stamps is not None:
                    indices = self.store.positions(keys)
                    causal_age = layer - self.stamps[indices].int()
                    a = feedback("age",causal_age,y,torch.empty(len(y)),gain)
                    self.stamps[indices] = layer
                    self.state_bytes += self.stamps.nbytes
                    self.logical_bytes += 2*len(keys)
                else:
                    a = gain
                old = self.store.get(keys)
                u = y + (a[:, None]*old if isinstance(a,torch.Tensor) else a*old)
                q = self.wire(u,2,rrows,send,layer)
                residual = self.store.put(keys,u-q)
                self.logical_bytes += 2*len(keys)*2*h
                self.diagnostic_energy[keys] = residual.square().sum(1)
            self.seconds += perf_counter() - t
            groups[remote] = q
        elif layer != 4 or self.name not in ("impulse","cancel1","cancel4","cancel8"):
            groups[remote] = self.wire(y,0,rrows,send,layer)
        out = torch.zeros(nt,h).index_add_(0,rows,groups).bfloat16()
        if self.name.startswith("cancel") or self.name in ("impulse", "later4"):
            # Full-model controlled intervention. Pay precisely the same vector in the
            # model representation that was introduced into the grouped MoE output.
            if layer == 4:
                baseline = out
                groups[remote] = codec(y) if self.name=="later4" else self.wire(y,2,rrows,send,layer)
                out = torch.zeros(nt,h).index_add_(0,rows,groups).bfloat16()
                self.impulse = out.float()-baseline.float()
                if self.name == "later4":
                    out = baseline
            if self.name == "later4" and layer == 8:
                out = (out.float()+self.impulse).bfloat16()
            if self.name.startswith("cancel") and layer == 4+int(self.name[6:]):
                out = (out.float()-self.impulse).bfloat16()
        self.sends += len(keys)
        self.layers.append(dict(layer=layer,sends=len(keys),revisits=int((prior>=0).sum()),
                                outstanding_sse=float(self.diagnostic_energy.sum()),
                                source_sse=float(y.square().sum())))
        return out


def summarize(output, reference, routes, ref_routes, ids, item):
    y = output[:-1].double()
    ref = reference[:-1].double()
    target = ids[1:,None]
    nll = y.logsumexp(1)-y.gather(1,target).flatten()
    delta = y-ref
    changed = (routes.sort().values!=ref_routes.sort().values).any(-1)
    return dict(id=item["id"],n=nll.numel(),nll_sum=float(nll.sum()),correct=int((y.argmax(-1)==target[:,0]).sum()),
                logit_sse=float(delta.square().sum()),logit_elements=delta.numel(),
                changed_routes=int(changed.sum()),routed=changed.numel(),layer_changed=changed.sum(-1).tolist())


def save(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n")
    os.replace(tmp,path)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path.home()/"Library/Caches/errorledger-olmoe")
    p.add_argument("--out",type=Path,default=HERE/"temporal_results/live")
    p.add_argument("--arms",nargs="+",choices=ARMS,default=list(ARMS))
    args = p.parse_args()
    items, digest = inputs(count=6,length=48)
    items = items[2:6]
    args.out.mkdir(parents=True,exist_ok=True)
    ids = torch.tensor([x["ids"] for x in items])
    model = seed_model(args.cache)
    native = native_routes = grouped_ref = grouped_routes = None
    arms = list(dict.fromkeys(["native","grouped",*args.arms]))
    probes = {}
    for name in arms:
        path = args.out/(name+".json")
        if path.exists() and name not in ("native","grouped"):
            raise FileExistsError(path)
        state = Live(name)
        begin = perf_counter()
        with instrument(model,state):
            y = model(ids,use_cache=False).logits
        elapsed = perf_counter()-begin
        routes = torch.stack(state.ids).reshape(16,*ids.shape,8)
        if name=="native":
            native, native_routes = y, routes
        if name=="grouped":
            grouped_ref, grouped_routes = y, routes
        assert torch.equal(routes[0],native_routes[0])
        rows = [summarize(y[i],native[i],routes[:,i],native_routes[:,i],ids[i],x) for i,x in enumerate(items)]
        diagnostic = name.startswith("cancel") or name in ("impulse","later4")
        versus_grouped = ([summarize(y[i],grouped_ref[i],routes[:,i],grouped_routes[:,i],ids[i],x)
                           for i,x in enumerate(items)] if diagnostic else None)
        if diagnostic:
            assert torch.equal(routes[:5],grouped_routes[:5])
        packets = collections.Counter()
        for layer in state.layers:
            low = name in ("age","ordinary","gain52","constant") or (diagnostic and name!="later4" and layer["layer"]==4)
            packets["code" if low else "bf16"] += layer["sends"]*(512 if low else 4096)
            packets["params"] += layer["sends"]*(256 if low else 0)
            packets["header"] += layer["sends"]*16
        assert sum(packets.values()) == state.wire_bytes
        record = dict(actual_serialized_bytes=state.wire_bytes,arm=name,ranks=32,input_manifest_sha256=digest,items=rows,versus_grouped=versus_grouped,
                      source_items=items,seconds=elapsed,codec_and_store_seconds=state.seconds,
                      state_bytes=state.state_bytes,logical_state_rw_bytes=state.logical_bytes,
                      return_bytes=dict(packets),extra_dispatch_bytes=0,
                      oracle_out_of_band_vector_bytes=(state.impulse.nbytes if (name.startswith("cancel") or name=="later4") else 0),
                      delay_histogram=dict(sorted(state.hist.items())),layers=state.layers)
        if name in ("impulse","later4"):
            probes[name]=(y[:,:-1,:].float()-grouped_ref[:,:-1,:].float()).flatten()
        if name=="cancel4" and "impulse" in probes and "later4" in probes:
            measured=(y[:,:-1,:].float()-grouped_ref[:,:-1,:].float()).flatten().double()
            early=probes["impulse"].double()
            late=probes["later4"].double()
            linear=early-late
            record["finite_response"]=dict(early_late_cosine=float(torch.dot(early,late)/(early.norm()*late.norm())),
                                           linear_rmse=float(linear.square().mean().sqrt()),
                                           observed_rmse=float(measured.square().mean().sqrt()),
                                           superposition_discrepancy_rmse=float((linear-measured).square().mean().sqrt()))
        if state.last is not None:
            record["unused_terminal_by_layer"] = [(state.last==i).sum().item() for i in range(16)]
        if path.exists():
            existing=json.loads(path.read_text())
            assert existing["items"]==rows and existing["source_items"]==items
        else:
            save(path,record)
        print(name,round(sum(r["nll_sum"] for r in rows)/sum(r["n"] for r in rows),6),round(elapsed,2),flush=True)


if __name__=="__main__":
    main()

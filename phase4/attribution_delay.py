"""Replay a pre-existing fixed-message development trace for retention attribution."""
from pathlib import Path
import json,sys
import torch
from attribution import HERE,CappedLedger
from codec import Arm,packet,decode
from common import filehash,save
from temporal_core import grouped
from method import Store

@torch.inference_mode()
def replay():
    torch.set_num_threads(1)
    src=HERE.parent/"phase3/temporal_results/trace.pt"
    data=torch.load(src,weights_only=True)
    a=Arm(bits=2,group=32,codec="offset")
    L,T,K,H=data["values"].shape
    # Preserve original flattened token home; use compact T-row trace indexing
    # for the sums and globally unique keys (including home when needed).
    tokens=data["tokens"].long()
    grid=[grouped(v,ids,8,tokens) for v,ids in zip(data["values"],data["ids"])]
    results=[]
    for name,cap in (("ordinary",None),("cap1",1),("cap2",2),("cap4",4),("unlimited",None)):
        ledger=CappedLedger(cap,H)
        dense=Store("q8",96,8,H) if name=="unlimited" else None
        cumulative=torch.zeros(T,H,dtype=torch.float64)
        diagnostics=[]
        old_events={}
        for l,(rows,owner,g,remote) in enumerate(grid):
            r=rows[remote];s=owner[remote];y=g[remote];keys=tokens[r]*8+s
            saved=raw=aged=corrected=expired=expired_e=hits=0
            if name!="ordinary":
                old,hit,discard,energy=ledger.begin(l,keys)
                if dense is not None:assert torch.equal(old,dense.get(keys))
                u=y+.75*old
                hits=int(hit.sum());raw=old.double().square().sum().item()
                corrected=(u-y).double().square().sum().item()
                expired=len(discard);expired_e=energy.sum().item()
                for k in keys[hit].tolist():aged+=l-old_events[k]
                for k in keys.tolist():old_events[k]=l
            else:u=y
            wire=packet(u,a,tokens[r],s,l)
            q=decode(wire,a,H)
            if name!="ordinary":
                new=ledger.commit(keys,u-q)
                if dense is not None:assert torch.equal(new,dense.put(keys,u-q))
                saved=new.double().square().sum().item()
            cumulative.index_add_(0,r,(q-y).double())
            diagnostics.append(dict(layer=l,sends=len(y),hits=hits,delay_sum=aged,
                written_sse=saved,reused_sse=raw,correction_sse=corrected,expired=expired,expired_sse=expired_e,
                direct_sse=(q-y).double().square().sum().item(),source_sse=y.double().square().sum().item(),
                persistent_bytes=ledger.nbytes,persistent_metadata=ledger.metadata_bytes,
                encoded_bytes=wire.nbytes))
        sums={k:sum(d[k] for d in diagnostics) for k in (
            "sends","hits","delay_sum","written_sse","reused_sse","correction_sse","expired","expired_sse","direct_sse","source_sse")}
        terminal=ledger.terminal_energy()
        assert abs(sums["written_sse"]-sums["reused_sse"]-sums["expired_sse"]-terminal)<max(1e-7,sums["written_sse"]*1e-8)
        results.append(dict(arm=name,**sums,terminal_sse=terminal,terminal_rows=len(ledger.keys),
            trace_raw_sum_rms=cumulative.square().mean().sqrt().item(),
            peak_bytes=ledger.peak_bytes,metadata_peak_bytes=ledger.peak_metadata_bytes,
            compaction_table_peak_bytes=ledger.peak_transient_bytes,by_layer=diagnostics))
    return dict(trace_sha256=filehash(src),tokens=T,hidden=H,layers=L,physical_ranks=8,
                eight_rank_dense_q8_for_actual_positions=T*7*(H+2*(H//64)),arms=results)
if __name__=="__main__":
    dest=HERE/"attribution_results/delay_trace.json"
    d=replay()
    save(dest,d)
    for x in d["arms"]:print(x["arm"],x["trace_raw_sum_rms"],x["peak_bytes"],x["hits"],x["expired_sse"],x["terminal_sse"])

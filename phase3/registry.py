"""Build machine-readable inventories from actual trials and registered decisions."""
from collections import Counter
import json
from pathlib import Path
from common import HERE,OUT,read,save
from codec import Arm

def main():
    entries=[]
    def append(stage,id_,source,**payload):
        entries.append(dict(stage=stage,id=id_,source=str(source),**payload))
    trace=read(OUT/"trace_screen.json")
    for row in trace["trials"]:
        append("codec trace",Arm(**row["arm"]).key,"results/trace_screen.json",relative_sse=row["relative_sse"],packet=row["packet_bytes"])
    append("codec trace","2D VQ","results/trace_screen.json",relative_sse=trace["vector"]["relative_sse"])
    for stage in ("screen","challenge","expanded","ranks","mixed","lambada","wiki","pg19","arc_challenge"):
        files=sorted((OUT/stage).rglob("*.json"))
        for p in files:
            d=read(p)
            rows=d["items"];n=sum(r["tokens"] for r in rows)
            append(stage,p.stem,str(p.relative_to(OUT.parent)),input_sha256=d["input_sha256"],targets=n,
                   nll=sum(r["nll_sum"] for r in rows)/n,persistent_bytes=d["persistent_state_bytes"],
                   active_seconds=d["seconds"])
    r=read(HERE/"spatial_results/oracle.json")
    for l in r["layers"]:
        for k,v in l["arms"].items():
            append("spatial suffix",f'{l["layer"]}/{k}',"spatial_results/oracle.json",per_item_nll=v["nll"])
    for p in sorted((HERE/"temporal_results/live").glob("*.json")):
        append("temporal live",p.stem,str(p.relative_to(HERE)))
    source="temporal_results/replay.json"
    replay=read(HERE/source)
    for group,results in replay.items():
        if isinstance(results,list):
            for i,result in enumerate(results):
                keys=("ranks","schedule","gain","storage","rule","sketch","scale_mode","train_prefix","test_prefix")
                append("fixed-message "+group,str(i),source,settings={k:result[k] for k in keys if k in result})
    source="spatial_results/trust.json"
    for k in read(HERE/source)["arms"]:append("spatial trust",k,source)
    for source,sections in [("efficiency_results/measurements.json",("codecs","state")),
                            ("efficiency_results/hadamard.json",("arms",)),
                            ("efficiency_results/offset.json",("records",)),
                            ("efficiency_results/packing.json",("wire_stage","full_generic","full_specialization"))]:
        data=read(HERE/source)
        for k in sections:
            sub=data[k]
            for i,v in (sub.items() if isinstance(sub,dict) else enumerate(sub)):
                append("efficiency "+k,str(i),source)
    for k in read(HERE/"transfer_results/summary.json")["roles"]:
        append("September checkpoint role",k,"transfer_results/summary.json")
    for i,r in enumerate(read(OUT/"offset_trace.json")):
        append("offset codec trace",Arm(**r["arm"]).key,"results/offset_trace.json",relative_sse=r["relative_sse"])
    save(OUT/"registry.json",dict(counts=dict(Counter(r["stage"] for r in entries)),records=entries))
if __name__=="__main__":main()

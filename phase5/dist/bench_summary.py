"""Summarize per-rank timing records for one identical live workload."""
from pathlib import Path
from statistics import median
import argparse,json
from hashlib import sha256

def run(src,notes):
    read=lambda p:json.loads(p.read_text())
    a=read(src/"rank0.json");s=a["settings"];rr=[read(src/f"rank{i}.json") for i in range(s["world"])]
    all_cases=set(a["measurement"])
    assert all(x["passed"] and set(x["measurement"])==all_cases for x in rr)
    result={}
    for name,m in a["measurement"].items():
        assert m["samples"] and m["warmup"]
        samples=[x["measurement"][name]["samples"] for x in rr]
        for all_ranks in zip(*samples):
            assert len({x["slowest_rank_ms"] for x in all_ranks})==1
        def per_rep(k):return [sum(row[k] for row in all_ranks) for all_ranks in zip(*samples)]
        stage_names=set().union(*(t["slowest_rank_stages_ms"] for t in m["samples"]))
        stages={k:median(x["slowest_rank_stages_ms"].get(k,0.) for x in m["samples"]) for k in sorted(stage_names)}
        result[name]=dict(stage_max_rank_ms_p50=stages,**{k:w for k,w in m.items() if k not in ("samples","warmup")},warmup=len(m["warmup"]),
            repeats=len(m["samples"]),aggregate_dispatch_bytes_p50=median(per_rep("local_dispatch_bytes")),
            aggregate_return_bytes_p50=median(per_rep("local_return_bytes")),
            aggregate_count_exchange_bytes_p50=median(per_rep("local_count_exchange_bytes")),
            aggregate_peak_ledger_bytes= max(per_rep("local_peak_ledger_bytes")))
    return dict(model=s["model"],backend=s["backend"],processes=s["world"],batch_per_rank=s["batch"],prompt=s["prompt"],
               generated=s["generate"],results=result,notes=notes,rank_sha256={f"rank{i}.json":sha256((src/f"rank{i}.json").read_bytes()).hexdigest() for i in range(s["world"])})
if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("--input",type=Path,required=True);a.add_argument("--output",type=Path,required=True)
    a.add_argument("--notes",default="");v=a.parse_args()
    v.output.write_text(json.dumps(run(v.input,v.notes),indent=2,allow_nan=False)+"\n")

"""Elect the lowest development loss under the budget, lock one experiment per model."""
import argparse
from pathlib import Path
import math
from io8 import HOME8,ROOT,read,sha,lock,canonical
from infer import load_rows,MARGIN
D=HOME8/"design"; C=HOME8/"codec"; S=HOME8/"schedules"
MODELS=("olmoe","granite")
IDS={"E1","E2","A1","A2","A3","S1","S2","R1"}
def measure(rows):
    return {k:dict(nll=sum(r["nll_sum"] for r in rs)/sum(r["tokens"] for r in rs),
                   bytes=sum(r["dispatch_bytes"]+r["return_bytes"] for r in rs),
                   targets=sum(r["tokens"] for r in rs),articles=len(rs)) for k,rs in rows.items()}
def primary(summary):
    names=[k for k in ("nv4_nv4","mx4_mx4","int4_int4") if summary[k]["nll"]<=summary["fp8_fp8"]["nll"]+MARGIN]
    return min(names,key=lambda k:(summary[k]["nll"],summary[k]["bytes"],k)) if names else "fp8_fp8"
def selection(m,candidate_file,extra_file=None,extra_dir=None):
    items=read(C/"dev/articles.json")["items"];base=read(C/"dev"/(m+"-baselines.json"))
    bdir=C/"results/baselines"/m;cdir=C/"results/candidates"/m
    rows=load_rows(bdir,items,model=m);assert rows.keys()==base.keys()
    alt=read(candidate_file); measured=load_rows(cdir,items,model=m)
    extras=[]
    if extra_file:
        additional=read(extra_file)
        additional_rows=load_rows(extra_dir,items,model=m)
        assert set(additional)-set(alt)=={"R1"}
        assert all(alt[k]==v for k,v in additional.items() if k in alt)
        alt.update(additional);measured["R1"]=additional_rows["R1"]
        extras=[extra_file,*sorted(extra_dir.glob("batch*.json"))]
    for k in alt:
        if k not in base and k not in IDS:raise ValueError(f"Unregistered method {k}")
        if k in base:
            assert base[k]==alt[k]
            for a,b in zip(rows[k],measured[k]):
                assert a["nll_sum"]==b["nll_sum"] and a["dispatch_bytes"]+a["return_bytes"]==b["dispatch_bytes"]+b["return_bytes"]
    assert set(alt)<=measured.keys()
    table=base|alt; outcome=measure(rows|{k:measured[k] for k in alt});p=primary(outcome)
    # Physical eligibility uses integer total bytes on identical articles.
    eligible=[k for k in table if 10*outcome[k]["bytes"]<=9*outcome[p]["bytes"]]
    gates={}
    if "E2" in table:
        design=S/"results"/(m+"_development_design.json")
        ent=read(design)["entropy"]["predict_fixed"]
        gates["E2"]=dict(sampled_packet=ent["passes_packet_gate"],
                        live_bytes_vs_uncoded=10*outcome["E2"]["bytes"]<=9*outcome["fp8_pred4"]["bytes"],
                        live_nll_vs_uncoded=outcome["E2"]["nll"]<=outcome["fp8_pred4"]["nll"])
        gate=HOME8/"metal/entropy_gate.json"
        extras.append(design)
        if gate.exists():
            gates["E2"]["latency"]=read(gate)[m]["passed"];extras.append(gate)
        elif all(gates["E2"].values()):raise ValueError("E2 latency gate is still pending")
        if not all(gates["E2"].values()):eligible=[k for k in eligible if k!="E2"]
    if not eligible:raise ValueError(f"No eligible finalist: {m}")
    winner=min(eligible,key=lambda k:(outcome[k]["nll"],outcome[k]["bytes"],k))
    ordinary=[dict(l,pred=False,feedback=False) for l in table[winner]]
    o=next((k for k,v in table.items() if v==ordinary),"matched_ordinary")
    roles=dict(primary=p,finalist=winner,ordinary=o,reference="bf16_grouped",fp8="fp8_fp8")
    methods={k:(ordinary if k==o else table[k]) for k in dict.fromkeys(["bf16_grouped","fp8_fp8",p,o,winner])}
    hashes={str(f.resolve().relative_to(ROOT)):sha(f) for f in [*extras,candidate_file,C/"dev"/(m+"-baselines.json"),*sorted(bdir.glob("batch*.json")),*sorted(cdir.glob("batch*.json"))]}
    return dict(model=m,scores=outcome,eligible=eligible,entropy_gates=gates,roles=roles,source_files=hashes,schedule_hashes={k:canonical(v) for k,v in table.items()}),methods
def release(stage):
    prereg=D/"preregistration.json";reg=read(prereg)
    assert all(sha(ROOT/k)==v for k,v in reg["files"].items())
    inputs={};roles={}
    for m in MODELS:
        methods=D/"methods"/(m+".json")
        docs=D/"inputs"/(m+"-confirm.json" if stage=="confirm" else "robust.json")
        inputs[m]=dict(docs_sha256=sha(docs),methods_sha256=sha(methods))
        roles[m]=read(D/"selection"/(m+".json"))["roles"]
    identity=[prereg,D/"selection/olmoe.json",D/"selection/granite.json",D/"infer.py",D/"choose.py",D/"checkpoints.json",D/"input_audit.json",D/"metal-final.json"]
    for m in MODELS:
        sd=read(D/"selection"/(m+".json"))
        assert all(sha(ROOT/p)==digest for p,digest in sd["source_files"].items())
    cfg={}
    for m in MODELS:
        paths=[C/"run.py",C/"live.py",C/"packets.py"]
        if any(layer["return"]=="fixed4" for layers in read(D/"methods"/(m+".json")).values() for layer in layers):
            paths.extend([S/"fixed.py",S/"fixed_wire.cpp",S/"tables.py",S/"results"/(m+"_tables.json")])
        cfg[m]={str(f.resolve().relative_to(ROOT)):sha(f) for f in paths}
    identity.extend([D/"io8.py"]+[p for p in (S/"fixed.py",S/"fixed_wire.cpp",S/"tables.py",S/"results/olmoe_tables.json",S/"results/granite_tables.json") if p.exists()])
    if stage=="robust":identity+=[D/"confirm-lock.json",HOME8/"results/confirm.json"]
    lock(D/(stage+"-lock.json"),dict(stage=stage,inputs=inputs,roles=roles,scorer_per_model=cfg,
         scorer={str(f.resolve().relative_to(ROOT)):sha(f) for f in [C/"run.py",C/"live.py",C/"packets.py"]},
         instruments={str(f.resolve().relative_to(ROOT)):sha(f) for f in identity},phase7_manifest=reg["phase7_manifest"]))
if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("stage",choices=["select","confirm","robust"]);ap.add_argument("--model",choices=MODELS)
    ap.add_argument("--extra-file",type=Path);ap.add_argument("--extra-dir",type=Path);ap.add_argument("--candidates",type=Path);a=ap.parse_args()
    if a.stage=="select":
        info,arm=selection(a.model,a.candidates,a.extra_file,a.extra_dir);lock(D/"selection"/(a.model+".json"),info);lock(D/"methods"/(a.model+".json"),arm)
        print(info["roles"],info["eligible"])
    else:release(a.stage)

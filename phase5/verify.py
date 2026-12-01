"""Read-only scientific checks. A complete run can write the Phase 5 evidence summary."""
import argparse
import csv
import hashlib
import importlib.util
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from collections import Counter,defaultdict
from functools import lru_cache
from pathlib import Path

sys.dont_write_bytecode=True
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
R=HERE/"results"; A=HERE/"algorithms"; P4=ROOT/"phase4"
MODELS=("olmoe","granite")
WIDTH={"olmoe":2048,"granite":1024};LAYERS={"olmoe":16,"granite":24}
SIZES=(1,8,32,96,256,1024,4096)
FROZEN=("grouped_bf16","fitted2","rotated2","phase3_cr","rotated_dual","shared32_plain","shared32_single","shared32_cr","wide3_cr","wide3_plain")
CACHES={"olmoe":Path(os.environ.get("RECT_CACHE",Path.home()/"Library/Caches/errorledger-olmoe")),
        "granite":Path(os.environ.get("RECT_GRANITE_CACHE",Path.home()/"Library/Caches/rectification-granite-1b"))}

class Pending(Exception):
    pass

def need(ok,why):
    if not ok:raise ValueError(str(why))

def require(path):
    if not path.is_file():raise Pending(str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path))
    return path

def read(p):
    return json.loads(require(p).read_text())

def sha(p):
    with require(p).open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()

def checked_files(folder,expected):
    for name,h in expected.items():need(sha(folder/name)==h,name)
    return len(expected)

def close(a,b,msg,tol=1e-10):
    need(np.allclose(a,b,rtol=tol,atol=tol,equal_nan=False),msg)

def prior():
    old=read(P4/"results/prior.json")
    old.update({"phase4/"+k:v for k,v in read(P4/"sha256.json")["sha256"].items()})
    old["phase4/sha256.json"]=sha(P4/"sha256.json")
    current={str(p.relative_to(ROOT)) for p in ROOT.rglob("*") if p.is_file() and not p.is_relative_to(HERE)}
    need(current==set(old),(current-set(old),set(old)-current))
    need(read(R/"prior.json")==old,"Phase 5 prior inventory")
    checked_files(ROOT,old)
    registry=read(R/"candidates.json")
    need(set(registry["arms"])==set(FROZEN) and registry["exploratory"]==["shared32_cr"],"registered candidate families")
    need(registry["prior_manifest"]==sha(R/"prior.json") and registry["phase4_freeze"]==sha(P4/"results/freeze.json"),"registry linkage")
    from study import registry as implementation
    from dataclasses import asdict
    need(registry["arms"]=={k:asdict(v) for k,v in implementation().items()},"reference algorithms")
    return dict(prior_files=len(old),prior_inventory_sha256=sha(R/"prior.json"),registry_sha256=sha(R/"candidates.json"))

def checkpoints():
    out={}
    for model in MODELS:
        p=CACHES[model];manifest=read(ROOT/"olmoe/results/manifest.json" if model=="olmoe" else P4/"granite_results/checkpoint.json")
        files=({k:v for k,v in manifest["input_file_sha256"].items() if not k.endswith(".parquet")} if model=="olmoe" else
               {k:v.get("bf16_sha256",v.get("sha256")) for k,v in manifest["files"].items()})
        shards=set(read(p/"model.safetensors.index.json")["weight_map"].values())
        need(shards=={k for k in files if k.endswith(".safetensors")},f"{model} checkpoint coverage")
        checked_files(p,files);out[model]=dict(revision=manifest["revision"],verified_files=len(files),bf16_shards=len(shards),
                        bytes=sum((p/k).stat().st_size for k in files))
    return out

def trace_path(m,layer):
    base=Path.home()/"Library/Caches"
    folder=(base/"rectification-phase4/pairs/dev/batch00" if m=="olmoe" else base/"rectification-phase5/algorithm-traces/granite/dev")
    return require(folder/f"{layer:02}.safetensors")

def formats(name,w):
    if name=="grouped_bf16":return 16+w*2
    if name.startswith("wide3"):return 16+3*w//8+2*(w//256)
    return 16+w//4+w//8

def banks(name):
    if name=="rotated_dual":return 2
    return int(name.endswith("_single") or name in ("shared32_cr","phase3_cr","wide3_cr"))

def timetables(record):
    samples=0
    for component,measure in record["components"].items():
        for source in ("gpu","sync_host"):
            if source not in measure:continue
            d=measure[source];raw=d["samples_us"]
            need(len(raw)>=20 and np.all(np.isfinite(raw)) and min(raw)>0,(component,source))
            # Raw samples have four decimals while summaries retain full precision.
            need(abs(np.median(raw)-d["p50_us"])<.00011 and abs(np.quantile(raw,.95)-d["p95_us"])<.00011,component)
            samples+=len(raw)
    return samples

def metal():
    check=read(R/"metal_check.json");checked_files(HERE/"metal",check["implementation"])
    expected={(m,k) for m in MODELS for k in FROZEN}
    need(len(check["cases"])==len(expected) and {(r["model"],r["name"]) for r in check["cases"]}==expected,"20 parity cases")
    for v in check["cases"]:
        need(v["width"]==WIDTH[v["model"]] and v["messages"]==55 and len(v["visits"])==3,v["name"])
        for j,x in enumerate(v["visits"]):
            need(x["layer_visit"]==j+1 and 0<=x["payload_equal_fraction"]<=1 and x["same_wire_decode_relative_rmse"]<1e-5 and
                x["recorded_input_relative_rmse"]<.012 and x["state_relative_rmse"]<.001,v["name"])
    controls=read(R/"metal_controls.json");source=(HERE/"metal/codec.metal").read_text()
    zero=source.replace("if(B)u+=.75f*","if(B)u+=0.f*")+"\n"+(HERE/"metal/diagnostic.metal").read_text()
    need(controls["implementation_source"]==sha(HERE/"metal/codec.metal") and
         controls["test_shader_sha256"]==hashlib.sha256(zero.encode()).hexdigest() and len(controls["rows"])==10,"Metal intervention source")
    for row in controls["rows"]:
        if "state" in row:need(row["identical_three_visits"] and row["nonzero_history_codes"]>0,row["state"])
        else:need(row["max_bound_fraction"]<=1 and row["exact_BF16"],row["control"])
    rows=[];samples=0
    for model in MODELS:
        w=WIDTH[model]
        for name in FROZEN:
            for n in SIZES:
                p=R/f"metal/{model}-{n:04}-{name}.json";d=read(p);t=d["participating_positions"]
                need((d["model"],d["name"],d["messages"],d["width"])==(model,name,n,w),p)
                need(d["packet_bytes"]==formats(name,w) and d["return_bytes"]==n*formats(name,w),p)
                need(d["state_bytes"]==banks(name)*t*7*(w+w//32),p)
                need(d["resident_buffer_bytes"]>=d["state_bytes"]+d["two_endpoint_model_weight_buffers"]+d["return_bytes"],p)
                pred=name.startswith("shared32")
                need(set(d["components"])==({"encode","decode","combine","path"}|({"predict_sender","predict_home"} if pred else set())),p)
                need(d["components"]["path"]["kernels"]==(8 if pred else 2),p)
                samples+=timetables(d);rows.append(p)
    extras={}
    for folder,ncase in (("tiled",42),("variants",70),("stages",14),("metal_warm",42)):
        files=list((R/folder).glob("*.json"))
        if len(files)<ncase:raise Pending(f"{folder}: {len(files)}/{ncase}")
        need(len(files)==ncase,folder)
        for p in files:
            d=read(p);samples+=timetables(d)
            if folder in ("tiled","variants"):
                need(d.get("endpoint_max",0)==0 and d.get("relative_rmse",d.get("predictor_relative_rmse",0))<1e-4,p)
        extras[folder]=len(files)
    return dict(parity_cases=len(expected),base_benchmarks=len(rows),additional=extras,latency_samples=samples,
                packet_sizes={m:{n:formats(n,WIDTH[m]) for n in FROZEN} for m in MODELS})

def cuda():
    folder=HERE/"cuda_results";d=read(folder/"host_parity.json")
    need(d["passed"] and d["device"]=="host" and d["checker_sha256"]==sha(HERE/"cuda_check.py"),"CPU simulator gate")
    checked_files(HERE/"cuda",d["simulator_source_sha256"])
    need(d["kernel_sha256"]==sha(HERE/"cuda/returns.cu") and d["fixture_sha256"]==sha(folder/"captured.safetensors"),"CUDA fixture")
    need(set(d["results"])=={f"{k}/{w}" for k in FROZEN for w in WIDTH.values()},"CUDA family/width pairs")
    for k,r in d["results"].items():
        need(r["wire_sha256"]==r["cpu_reference_wire_sha256"] and r["q8_sha256"]==r["cpu_reference_q8_sha256"] and
             sum(r.get(q,0) for q in ("header_different","code_different","parameter_different","state_code_different","state_scale_different"))==0,k)
    ptx=read(folder/"offline_build.json")
    need(ptx["source_sha256"]==d["kernel_sha256"] and len(ptx["modules"])==7 and
         all(len(v["entries"])==3 for v in ptx["modules"].values()),"offline cross-compilation")
    llvm_dir=Path(os.environ.get("RECT_OFFLINE_LLVM",Path.home()/"Library/Caches/rectification-phase5/offline-llvm"))
    compiled=False
    if (llvm_dir/"llvmlite").is_dir() and shutil.which("clang++"):
        with tempfile.TemporaryDirectory() as td:
            target=Path(td)/"offline-rebuild.json"
            env=os.environ.copy();env["PYTHONPATH"]=str(llvm_dir)+os.pathsep+env.get("PYTHONPATH","")
            subprocess.run([sys.executable,"-B",str(HERE/"cuda_offline.py"),"--output",str(target)],
                           env=env,check=True,stdout=subprocess.DEVNULL)
            check=read(target);need(check["modules"]==ptx["modules"] and check["source_sha256"]==ptx["source_sha256"],
                                    "independent SM80 PTX rebuild")
            compiled=True
    s=read(folder/"host_stress.json");checked_files(HERE,s["code_sha256"])
    count=lambda k:sum(r[k] for r in s["summary"].values())
    physical=Path(os.environ.get("RECT_CUDA_PARITY",folder/"cuda_parity.json"))
    optional="unavailable on recorded host" if read(R/"hardware.json")["cuda_devices"]==0 else "pending runtime execution"
    if physical.exists():
        g=read(physical);need(g["device"]=="cuda" and g["passed"] and g["matches_frozen_m4_digests"] and g["kernel_sha256"]==d["kernel_sha256"],"physical CUDA gate")
        optional=g["hardware"]
    benchmark=Path(os.environ.get("RECT_CUDA_BENCH",folder/"benchmark.json"))
    runtime_cases=0
    if benchmark.exists():
        b=read(benchmark);need(physical.exists() and b["gate_sha256"]==sha(physical) and b["kernel_sha256"]==d["kernel_sha256"] and b["hardware"]==optional,"CUDA timing gate")
        for z in b["results"]:
            need(z["packet_bytes"]==formats(z["arm"],z["width"]),z["arm"])
            for op,q in z["measurements"].items():
                data=q["warmed_samples_us"]
                need(len(data)>0 and min(data)>0,op)
                close([q["us_p50"],q["us_p95"]],np.percentile(data,[50,95]),op)
        runtime_cases=len(b["results"])
    return dict(physical_cuda_benchmark_cases=runtime_cases,offline_ptx_recompiled=compiled,host_packet_observations=sum(r["packets"] for r in d["results"].values()),offline_ptx_kernels=21,
                stress_codes=count("codes"),stress_code_disagreements=count("codes_different"),
                stress_parameter_byte_disagreements=count("parameter_bytes_different"),physical_cuda=optional)

def gloo():
    folder=HERE/"dist/results";results=[]
    for name,model,world in (("olmoe2","olmoe",2),("olmoe4","olmoe",4),("olmoe8r","olmoe",8),("granite2","granite",2)):
        d=read(folder/(name+"-gloo.json"))
        need(d["passed"] and d["backend"]=="gloo" and d["world"]==world and d["model"]==model,name)
        checked_files(ROOT,d["source_sha256"])
        need(len(d["rank_devices"])==world and all(v["device"]=="cpu" and v["backend"]=="gloo" for v in d["rank_devices"]),name)
        for k,v in d["metrics"].items():
            a=v["per_forward_aggregate"]
            need(v["passed"] and a["dispatch_padding_bytes"]==a["fixed_row_dispatch_bytes"]-a["logical_dispatch_bytes"]>=0,k)
            need(v["tested_packets"]==2*a["remote_messages"]==2*sum(a["remote_per_sender_rank"]),k)
            if k in FROZEN:need(a["return_bytes"]==formats(k,WIDTH[model])*a["remote_messages"],k)
        results.append(dict(name=name,cases=d["cases"],layers=d["layers"],world=world))
    live={}
    rootcache=Path(os.environ.get("RECT_DIST_CACHE",Path.home()/"Library/Caches/rectification-phase5/dist"))
    for result in results:
        name=result["name"];fixture=rootcache/name;rank_out=rootcache/(name+"-gloo-check")
        if (fixture/"manifest.json").exists() and (rank_out/"rank0.json").exists():
            with tempfile.TemporaryDirectory() as td:
                report=Path(td)/"replayed.json"
                subprocess.run([sys.executable,"-B",str(HERE/"dist/verify.py"),"--fixture",str(fixture),"--out",str(rank_out),"--report",str(report)],
                               check=True,stdout=subprocess.DEVNULL)
                need(read(report)==read(folder/(name+"-gloo.json")),f"rank artifact replay: {name}")
            result["raw_rank_packets_rechecked"]=True
        else:raise Pending(f"{name} local raw rank cache; reproduce with phase5/dist/run_checks.sh")
    for model in MODELS:
        fixture=HERE/"dist/fixtures";meta=read(fixture/(model+".json"))
        need(meta["capture_sha256"]==sha(fixture/(model+".safetensors")) and
             meta["split_sha256"]==sha(P4/"results/dev.json") and
             meta["reference_fixture_sha256"]==read(folder/(model+"2-gloo.json"))["fixture_sha256"],model)
        path=folder/(model+"-live");d=read(path/"summary.json");checked_files(path,d["rank_files"])
        for k in d["rank_files"]:need(read(path/k)["passed"],k)
        with tempfile.TemporaryDirectory() as td:
            output=Path(td)/"summary.json"
            subprocess.run([sys.executable,"-B",str(HERE/"dist/summarize.py"),"--quality",str(path),"--output",str(output)],
                           check=True,stdout=subprocess.DEVNULL)
            need(read(output)==d,(model,"complete inference metrics reconstructed from rank-level quality scores"))
        need(d["processes"]==2 and len(d["articles"])==2,model)
        for k,v in d["metrics"].items():close(math.exp(v["mean_nll"]),v["perplexity"],k)
        live[model]=list(d["metrics"])
    loopback=[]
    for folder in sorted((HERE/"dist/results").glob("*-loopback-bench")):
        record=read(folder/"summary.json")
        need(record["backend"]=="gloo" and record["processes"]==2,folder)
        checked_files(folder,record["rank_sha256"])
        need(set(record["rank_sha256"])=={"rank0.json","rank1.json"},folder)
        with tempfile.TemporaryDirectory() as td:
            output=Path(td)/"summary.json"
            subprocess.run([sys.executable,"-B",str(HERE/"dist/bench_summary.py"),"--input",str(folder),"--output",str(output),
                            "--notes",record["notes"]],check=True,stdout=subprocess.DEVNULL)
            need(read(output)==record,(folder,"bench stage/ledger/communication reaggregation"))
        B=record["batch_per_rank"]*record["processes"]
        for rank_file in record["rank_sha256"]:
            rr=read(folder/rank_file);fingerprint=rr["settings"]["software"]
            checked_files(ROOT,fingerprint["protocol"]);need(fingerprint["inference"]==sha(HERE/"dist/inference.py"),rank_file)
            for k,v in rr["measurement"].items():
                samp=v["samples"]
                pre=[x["prefill_ms"] for x in samp];wall=[x["slowest_rank_ms"] for x in samp]
                dec=[y for x in samp for y in x["decode_step_ms"]]
                for tag,values in (("ttft_ms",pre),("itl_ms",dec),("request_ms",wall)):
                    close([v[tag+"_p50"],v[tag+"_p95"]],np.percentile(values,[50,95]),(rank_file,k,tag))
                close([v["prefill_tokens_s"],v["decode_tokens_s"],v["generated_tokens_s_end_to_end"]],
                      [B*record["prompt"]*1e3/np.median(pre),B*1e3/np.median(dec),
                       B*record["generated"]*1e3/np.median(wall)],(rank_file,k,"rate from raw intervals"))
        for key,q in record["results"].items():
            need(q["repeats"]>=4 and q["warmup"]>=1 and q["ttft_ms_p50"]>0 and q["ttft_ms_p95"]>=q["ttft_ms_p50"],key)
        loopback.append(dict(model=record["model"],candidates=list(record["results"]),summary_sha256=sha(folder/"summary.json")))
    remote=[]
    reports=list((HERE/"dist/results").glob("*-nccl.json"))
    if os.environ.get("RECT_NCCL_REPORT"):reports.append(Path(os.environ["RECT_NCCL_REPORT"]))
    for path in reports:
        d=read(path);need(d["passed"] and d["backend"]=="nccl" and d["world"]==len(d["rank_devices"])>=2,path)
        checked_files(ROOT,d["source_sha256"])
        need(all(r["backend"]=="nccl" and r["cuda"] and r["capability"] for r in d["rank_devices"]),path)
        need(all(v["passed"] for v in d["metrics"].values()),path)
        remote.append(dict(report_sha256=sha(path),world=d["world"],model=d["model"]))
    return dict(gloo=results,live_two_rank=live,loopback_benchmarks=loopback,verified_external_nccl=remote,
                physical_nccl="unavailable on recorded host" if not read(R/"hardware.json")["nccl"] else "see available NCCL reports")

def label(a):
    if a["method"]=="native":return "native"
    if not a["prediction"]:return ("fitted" if a["codec"]=="offset" else "rotated")+("_dual" if a["method"]=="echo" else "")
    return a["prediction"]+"_"+a.get("policy","on")+("_single" if a["method"]=="single" else "")

def weight_file(model,name,i):
    if name in ("mean","shared32") or (model=="olmoe" and name=="shared8"):
        return P4/("prediction_results" if model=="olmoe" else "granite_results")/"models"/name/f"{i:02}.safetensors"
    return A/"results/weights"/model/name/f"{i:02}.safetensors"

def development():
    lock=read(A/"freeze.json");checked_files(A,lock["source_sha256"]);checked_files(A,lock["calibration_sha256"])
    need(lock["development_sha256"]==sha(P4/"results/dev.json") and lock["fit_sha256"]==sha(P4/"results/fit.json"),"fit/dev bindings")
    out={}
    for m in MODELS:
        r=lock["selection"][m];checked_files(A,r["run_hashes"])
        nll={}
        for fn in r["run_hashes"]:
            run=read(A/fn);k=label(run["arm"]);q=run["items"]
            nll[k]=sum(x["nll_sum"] for x in q)/sum(x["tokens"] for x in q)
            close(r["metrics"][k]["nll"],nll[k],k)
        need(set(nll)==set(r["metrics"]),"development arms")
        weights=read(A/"results"/(m+"_fit.json"))
        need(weights["fit_articles"]==lock["fit_sha256"],"predictor fit membership")
        for w,hashes in weights["weights"].items():
            need(len(hashes)==LAYERS[m],w)
            for i,h in enumerate(hashes):need(sha(weight_file(m,w,i))==h,(m,w,i))
        eligible=[v+"_on" for v in ("shared8","shared16","int8") if nll[v+"_on"]<=nll["shared32_on"]+.025]
        need(set(eligible)==set(r["eligible"]),m)
        rank={"shared8_on":8,"shared16_on":16,"int8_on":32}
        if eligible:
            best=min(nll[k] for k in eligible)
            chosen=min((k for k in eligible if nll[k]<=best+.01),key=lambda k:rank[k])
        else:chosen=None
        need(chosen==r["simplification"],m)
        registered={label(a) for a in lock["arms"][m]}
        if chosen:need(chosen in registered,"simplification freeze")
        for pred,z in r["gates"].items():
            k=z["dev_best"];gain=nll[pred+"_on"]-nll[k]
            close(gain,z["gain"],pred);need(z["admitted"]==(gain>=.01),pred)
            if z["admitted"]:need({k,pred+"_on",pred+"_static",pred+"_random"}<=registered,pred)
        gain=nll["shared32_on_single"]-nll["shared32_energy_single"]
        need(("shared32_energy_single" in registered)==(gain>=.01),m)
        observations=read(A/"results/verification.json")[m]
        for role in ("plain","single"):
            need(all(x["exact_combine"] and x["exact_reset"] and x["exact_packet_and_cost_totals"] for x in observations["parity"][role]),(m,role))
        for variant,rk in (("mean",0),("shared8",8),("shared16",16),("shared32",32),("int8",32),("latent",32)):
            d=observations["cost"][variant];w=WIDTH[m];ex=64 if m=="olmoe" else 32
            nparams=(ex*w+2*w*rk+ex*rk*rk)*LAYERS[m]
            storage=nparams+nparams//32 if variant=="int8" else 2*nparams
            need(d["parameter_values"]==nparams and d["stored_weight_bytes_per_virtual_rank"]==storage and
                 d["stored_weight_bytes_8_ranks"]==storage*8,(m,variant))
        rep=read(A/"results/replication.json")[m]
        for key,z in rep.items():
            olddirs=(P4/"results/dev",P4/"results/dev_extra") if m=="olmoe" else (P4/"granite_results/posthoc_dev",)
            path=next((dr/z["old_file"] for dr in olddirs if (dr/z["old_file"]).exists()),None)
            new=A/"results"/m/"dev/batch00"/(key+".json")
            need(path and sha(path)==z["old_sha256"] and sha(new)==z["new_sha256"],key)
            previous=read(path)["items"];observed=read(new)["items"]
            need(len(previous)==len(observed)==z["articles"],key)
            for a,b in zip(previous,observed):need(a["id"]==b["id"] and all(a[f]==b[f] for f in z["exact_fields"]),key)
        out[m]=dict(exact_historical_reproductions=len(rep),development_arms=len(nll),frozen_cpu_arms=sorted(registered),physical_weight_files=sum(len(v) for v in weights["weights"].values()))
    return out

@lru_cache(None)
def docs(model):
    rows=read(HERE/"inputs/validation.json")["items"]
    if model=="granite":
        from transformers import AutoTokenizer
        tok=AutoTokenizer.from_pretrained(CACHES[model],local_files_only=True)
        return [dict(id=r["id"],cluster=r["cluster"],ids=tok(r["text"],add_special_tokens=False)["input_ids"]) for r in rows]
    return rows

def fresh():
    manifest=read(HERE/"inputs/validation.json");rows=docs("olmoe")
    need(manifest["algorithm_freeze"]==sha(A/"freeze.json") and manifest["seed"]==51045,"fresh split provenance")
    from transformers import AutoTokenizer
    import pyarrow.parquet as pq
    sys.path.insert(0,str(P4));from documents4 import articles
    archive=CACHES["olmoe"];src=archive/"phase4-wiki-train.parquet"
    need(sha(src)==manifest["source_sha256"]==read(P4/"results/fit.json")["source_sha256"],"fresh corpus")
    old=set().union(*({r["cluster"] for r in read(P4/f"results/{stage}.json")["items"]} for stage in ("fit","dev","select","confirm")))
    for name in ("test","validation"):old.update(articles(pq.read_table(archive/(name+".parquet"),columns=["text"])["text"].to_pylist()))
    corpus=articles(pq.read_table(src,columns=["text"])["text"].to_pylist())
    pool=sorted(k for k,v in corpus.items() if len(v)>=1500 and k not in old)
    gen=np.random.default_rng(51045);idx=gen.permutation(len(pool))[:48]
    need(len(old)==manifest["prior_titles"] and len(pool)==manifest["eligible_new_articles"] and len(rows)==48,"article counts")
    need(len({r["cluster"] for r in rows})==len({r["id"] for r in rows})==48,"distinct article IDs")
    tok=AutoTokenizer.from_pretrained(archive,local_files_only=True)
    for r,i in zip(rows,idx):
        k=pool[i];enc=tok(corpus[k],add_special_tokens=False,return_offsets_mapping=True,verbose=False)
        j=int(gen.integers(len(enc["input_ids"])-63));offset=enc["offset_mapping"]
        need(k==r["cluster"] and r["id"]==f"p5-{i}-{j}" and j==r["offset"] and
             r["ids"]==enc["input_ids"][j:j+64] and r["text"]==corpus[k][offset[j][0]:offset[j+63][1]],r["id"])
    return dict(fresh_distinct_articles=48,excluded_titles=len(old),eligible_titles=len(pool),input_sha256=sha(HERE/"inputs/validation.json"),
                scoring_targets={m:sum(len(x["ids"])-1 for x in docs(m)) for m in MODELS})

def metric_guard(r,n,vocab,layers,cpu=False):
    ordered=("tokens","correct","n_logits","logit_sse","route_total","route_changed") if cpu else ("n","correct","logits","logit_sse","routes","route_changed")
    nt,h,logits,err,rt,changed=(r[k] for k in ordered)
    need(nt==n and 0<=h<=nt and logits>0 and logits%vocab==0 and math.isfinite(err) and err>=0 and
         rt==layers*(n+1) and 0<=changed<=rt and np.isfinite(r["nll_sum"]) and r["nll_sum"]>=0,("score counts",nt,h,logits,rt,changed,n,vocab))
    need(logits==n*vocab,("teacher-forced logit coordinates",n,vocab,logits))
    if not cpu:need(0<=r["top1_diff"]<=n and math.isfinite(r["max_abs"]) and r["max_abs"]>=0,"logit diagnostics")

def cpu_costs(row):
    if "layers" in row:return {k:sum(v) for k,v in row["layers"].items()}
    return row.get("cost",{})

def verify_cpu_costs(rows,summary,name,w):
    predicted="prediction_use" in summary
    agg=Counter()
    for row in rows:
        need(row["route_changed"]<=row["missing_experts"]<=8*row["route_changed"],(name,"changed expert count"))
        if name=="native":
            need(row["max_logit"]==row["logit_sse"]==row["route_changed"]==0,"native identity")
            continue
        a=cpu_costs(row);n=a["remote"]
        need(n>0 and a["payload"]==n*w//4 and a["scales"]==n*w//8 and a["header"]==16*n and
             a["encoded_bytes"]==a["payload"]+a["scales"]+a["header"],(name,"per-article physical packet components"))
        extra=a["base_dispatch"]-n*(2*w+16)
        need(3*n<=extra<=24*n and extra%3==0,(name,"dispatch slots"))
        need(a.get("state_traffic",0)==2*banks(name)*n*(w+w//32),(name,"read/write q8 histories"))
        if predicted:need(a["predicted"]+a["bypassed"]==n and 0<=a["half"]<=a["predicted"] and a["endpoint_max"]==0,(name,"receiver predictor"))
        agg.update(a)
    n=agg["remote"]
    expected=dict(documents=len(rows),targets=sum(r["tokens"] for r in rows),max_logit=max(r["max_logit"] for r in rows),
                  state_bytes_per_padded_position=7*banks(name)*(w+w//32),
                  expert_slot_missing=sum(r["missing_experts"] for r in rows)/(8*sum(r["route_total"] for r in rows)))
    if n:
        base=n*(2*w+16);ret=agg["encoded_bytes"];dispatch=agg["base_dispatch"]
        expected.update(remote_messages=n,packet_bytes=ret/n,return_bytes=ret,ledger_update_bytes=agg["state_traffic"],
                        dispatch_bytes=dispatch,return_plus_dispatch_bytes=ret+dispatch,return_saving=1-ret/base,
                        total_saving=1-(ret+dispatch)/(base+dispatch),return_relative_l2=(agg["direct_sse"]/agg["source_sse"])**.5)
        if predicted:expected.update(prediction_use=agg["predicted"]/n,half=agg["half"]/n,max_endpoint_difference=0)
        for field in ("predictor_macs_two_endpoints","unshared_parameter_values_read"):
            if field in summary:expected[field]=agg[field]
    for field,v in expected.items():close(summary[field],v,(name,field))

def cpu_validation():
    lock=read(A/"freeze.json");out={};missing=[]
    for m in MODELS:
        rows=docs(m);folder=A/"results"/m/"validation"
        if not (folder/"plan.json").exists():missing.append(f"{m} CPU plan");continue
        p=read(folder/"plan.json")
        need(p["arms"]==lock["arms"][m] and p["article_ids"]==[r["id"] for r in rows] and
             p["inputs_sha256"]==sha(HERE/"inputs/validation.json"),f"{m} CPU plan")
        arms={label(a):{k:v for k,v in a.items() if k!="type"} for a in p["arms"]}
        vocab=read(CACHES[m]/"config.json")["vocab_size"]
        records=defaultdict(list)
        for b in range(3):
            chunk=rows[b*16:b*16+16];tag=hashlib.sha256(json.dumps(chunk,sort_keys=True).encode()).hexdigest()
            seen=set()
            for path in sorted((folder/f"batch{b:02}").glob("*.json")):
                d=read(path);k=label(d["arm"])
                need(k not in seen and d["arm"]==arms[k] and d["input_sha256"]==tag,path)
                need(len(d["items"])==len(chunk),path)
                for r,x in zip(d["items"],chunk):
                    need(r["id"]==x["id"] and r["cluster"]==x["cluster"],path)
                    metric_guard(r,len(x["ids"])-1,vocab,LAYERS[m],True)
                    need(sum(r["layer_changed"])==r["route_changed"] and r["layer_changed"][0]==0,path)
                    records[k].append(r)
                need(d["persistent_state_bytes"]==banks(k)*7*d["padded_positions"]*(WIDTH[m]+WIDTH[m]//32),path)
                seen.add(k)
            if seen!=set(arms):missing.append(f"{m} CPU batch {b}: {len(seen)}/{len(arms)} arms")
        if any(len(records[k])!=48 for k in arms):continue
        target=A/"results"/f"{m}_validation_summary.json"
        if not target.exists():missing.append(f"{m} CPU summary");continue
        summary=read(target)
        need(set(summary["metrics"])==set(arms),"CPU validation labels")
        draws=bootstrap_counts(51024)
        series={}
        for k,q in records.items():
            verify_cpu_costs(q,summary["metrics"][k],k,WIDTH[m])
            series[k]=resamples(q,draws,True)
            for field,x in series[k].items():
                close(summary["metrics"][k][field],x[0],(m,k,field))
            close(summary["metrics"][k]["perplexity"],math.exp(series[k]["nll"][0]),k)
        references={"fitted","rotated","rotated_dual","shared32_on","shared32_on_single"}
        contrast_keys={k+" minus "+j for k,a in arms.items() for j,b in arms.items() if k!=j and
                       (j in references or a["prediction"] and a["prediction"]==b["prediction"])}
        need(set(summary["paired"])==contrast_keys,(m,"planned CPU contrasts"))
        for names,metrics in summary["paired"].items():
            need(set(metrics)=={"nll","accuracy","routing_changed","logit_rmse"},(m,names,"four paired metrics"))
            a,b=names.split(" minus ")
            for field,z in metrics.items():
                x=series[a][field]-series[b][field]
                close([z["point"],z["lower"],z["upper"]],[x[0],*np.percentile(x[1:],[2.5,97.5])],(m,names,field))
        out[m]=dict(arms=len(arms),article_records=sum(map(len,records.values())),paired_contrasts=len(summary["paired"]))
    if missing:raise Pending("; ".join(missing))
    return out

def challenger_names(m):
    r=read(A/"freeze.json")["selection"][m];out=set()
    if r["simplification"]:out.add("new_"+r["simplification"].split("_")[0])
    for k,z in r["gates"].items():
        if z["admitted"] and z["dev_best"]==k+"_energy":out.add("new_"+k+"_energy")
    if r["single_history_energy_gain"]>=.01:out.add("new_shared32_energy_single")
    return out

@lru_cache(None)
def metal_raw(m):
    rows=docs(m);names={"native",*FROZEN,*challenger_names(m)};raw={};w=WIDTH[m];observed=0
    vocab=read(CACHES[m]/"config.json")["vocab_size"]
    for name in sorted(names):
        results=[];refrows=[];physical=dispatch=peak=0;times=defaultdict(list)
        for b in range(6):
            path=R/f"hybrid/{m}/batch{b:02}-{name}.json"
            if not path.is_file():continue
            observed+=1;d=read(path);q=rows[b*8:b*8+8]
            need(d["model"]==m and d["name"]==name and d["inputs_sha256"]==sha(HERE/"inputs/validation.json"),path)
            hashes=dict(d["implementation"]);need(hashes.pop("freeze")==sha(A/"freeze.json"),path);checked_files(HERE/"metal",hashes)
            active="native" if name=="native" else "metal"
            want={active}|({"reference"} if b==0 and name in FROZEN else set())
            need(set(d["timings"])==want and len(d["rows"])==len(q)*len(want),path)
            measured=d["timings"][active]
            mode=measured.get("timing_mode","sequential complete eager forward")
            times[mode].append((measured["full_ms"],sum(len(x["ids"])-1 for x in q)))
            cpu={r["id"]:r["vs_native"] for r in d["rows"] if r["engine"]=="reference"}
            for e in want:
                selected=[r for r in d["rows"] if r["engine"]==e]
                need([r["id"] for r in selected]==[x["id"] for x in q],path)
                for r,x in zip(selected,q):
                    stats=r["vs_native"];metric_guard(stats,len(x["ids"])-1,vocab,LAYERS[m])
                    if name=="native":need(stats["logit_sse"]==0 and stats["route_changed"]==0,path)
                    if e==active:results.append(stats)
                    if e=="metal" and "reference" in want:
                        ref=r["vs_reference"];metric_guard(ref,len(x["ids"])-1,vocab,LAYERS[m]);refrows.append(ref|{"cpu_loss":cpu[r["id"]]["nll_sum"]})
                        need(ref["nll_sum"]==stats["nll_sum"] and ref["correct"]==stats["correct"],path)
                        if name=="grouped_bf16":need(ref["max_abs"]==ref["route_changed"]==0,path)
                tm=d["timings"][e];need(tm["full_ms"]>0,path)
                if e!="metal":continue
                need(len(tm["wire"])==len(tm["gpu_path_us"])==LAYERS[m] and min(tm["gpu_path_us"])>0,path)
                padded=8*math.ceil(max(len(x["ids"]) for x in q)/8)*8
                for l in tm["wire"]:
                    count=np.array(l["messages"]);data=np.array(l["returns"]);outward=np.array(l["dispatch"])
                    need(len(count)==8 and np.all(count>=0) and np.array_equal(data,count*formats(name,w)),path)
                    expert=outward-count*(2*w+16)
                    need(np.all(expert>=3*count) and np.all(expert<=24*count) and np.all(expert%3==0),path)
                    need(l["state_bytes"]==banks(name)*7*padded*(w+w//32) and l["gpu_resident"]>=l["state_bytes"],path)
                    physical+=int(data.sum());dispatch+=int(outward.sum());peak=max(peak,l["gpu_resident"])
        if len(results)<48:continue
        need(len(results)==48 and len(refrows)==(8 if name in FROZEN else 0),name)
        nt=sum(x["n"] for x in results);nr=sum(x["n"] for x in refrows)
        modes={}
        for mode,z in times.items():
            elapsed=np.array([x[0] for x in z])
            modes[mode]=dict(batches=len(z),active_or_wall_p50_ms=np.median(elapsed),active_or_wall_p95_ms=np.quantile(elapsed,.95),
                             scored_targets_per_active_or_wall_s=1000*sum(x[1] for x in z)/elapsed.sum())
        extra=dict(cpu_comparison_targets=nr,resident_Metal_buffers_peak_B=peak)
        if len(modes)==1:
            one=next(iter(modes.values()));extra.update(p50_forward_batch_ms=one["active_or_wall_p50_ms"],
                p95_forward_batch_ms=one["active_or_wall_p95_ms"],scored_targets_per_host_second=one["scored_targets_per_active_or_wall_s"])
        if refrows:
            extra.update(reference_relative_delta_nll=sum(x["nll_sum"]-x["cpu_loss"] for x in refrows)/nr,
                         reference_argmax_change=sum(x["top1_diff"] for x in refrows)/nr,
                         reference_logit_rmse=(sum(x["logit_sse"] for x in refrows)/sum(x["logits"] for x in refrows))**.5,
                         reference_route_change=sum(x["route_changed"] for x in refrows)/sum(x["routes"] for x in refrows))
        raw[name]=(results,physical,dispatch,extra,modes)
    if observed<6*len(names):raise Pending(f"{m} checked {observed}/{6*len(names)} hybrid batch/arm records")
    return raw

def staged_semantics():
    checked={}
    for m in MODELS:
        gate=read(HERE/f"metal/staged-validation-{m}.json")
        need(gate["passed"] and gate["model"]==m and len(gate["development_docs"])==2,m)
        need(set(gate["development_docs"])<={x["id"] for x in read(P4/"results/dev.json")["items"]},m)
        hashes=dict(gate["implementation"]);need(hashes.pop("freeze")==sha(A/"freeze.json"),m)
        checked_files(HERE/"metal",hashes)
        need(set(gate["cases"])=={"native/native","grouped_bf16/metal","shared32_single/reference","shared32_single/metal"},m)
        for k,q in gate["cases"].items():
            need(q["exact_logits"] and q["exact_routing"] and q["exact_per_layer_wire_and_resident_bytes"] and q["max_abs"]==0,k)
        checked[m]=dict(direct_full_model_cases=len(gate["cases"]),normal_entry_logit_elements=sum(x["logit_elements"] for x in gate["cases"].values()))
    return checked

def hybrid():
    out={};missing=[]
    for m in MODELS:
        try:raw=metal_raw(m)
        except Pending as err:missing.append(str(err));continue
        out[m]=dict(articles_per_arm=48,arms=sorted(raw),frozen_cpu_parity_articles_per_arm=8,
                    article_records=48*len(raw),targets=sum(x["n"] for x in raw["native"][0]))
        folder=R/"hybrid"/m
        if not (folder/"greedy.json").is_file():missing.append(f"{m} greedy trajectories");continue
        g=read(folder/"greedy.json");expected={(doc["id"],name,e) for doc in docs(m)[:2] for name in
                ("native","grouped_bf16","rotated2","rotated_dual","shared32_plain","shared32_single","wide3_cr") for e in
                (("reference",) if name=="native" else ("reference","metal"))}
        seen={(x["id"],x["name"],x["engine"]) for x in g["rows"]}
        if seen<expected:missing.append(f"{m} greedy {len(seen)}/{len(expected)} trajectories");continue
        need(seen==expected and len(seen)==len(g["rows"]),m)
        need(g["inputs"]==sha(HERE/"inputs/validation.json"),m)
        h=dict(g["implementation"]);need(h.pop("freeze")==sha(A/"freeze.json"),m);checked_files(HERE/"metal",h)
        if "batch" in g:need(g["batch"]==2 and g["initial_prompt_tokens"]==[24,24],m)
        vocab=read(CACHES[m]/"config.json")["vocab_size"]
        for x in g["rows"]:
            need(len(x["generated"])==len(x["times"])==6 and all(0<=t<vocab for t in x["generated"]),m)
            need(all(t["full_ms"]>0 and all(v>0 for v in t["gpu_path_us"]) for t in x["times"]),m)
        by={(x["id"],x["name"],x["engine"]):x["generated"] for x in g["rows"]}
        for doc in docs(m)[:2]:
            key=doc["id"]
            need(by[key,"grouped_bf16","reference"]==by[key,"grouped_bf16","metal"],(m,"grouped greedy implementation parity"))
        out[m]["greedy_trajectories"]=len(seen)
    if missing:raise Pending("; ".join(missing))
    return out

@lru_cache(None)
def bootstrap_counts(seed):
    # Independent reaggregation via cluster multiplicities. The scientific
    # analysis indexes and resums whole, repeated article rows for each draw.
    sampled=np.random.default_rng(seed).integers(48,size=(16000,48))
    counts=np.zeros((len(sampled),48),dtype=np.float64)
    np.add.at(counts,(np.arange(len(sampled))[:,None],sampled),1)
    return counts

def resamples(q,draws,cpu=False):
    fields=(("nll","nll_sum","tokens"),("accuracy","correct","tokens"),("logit_rmse","logit_sse","n_logits"),
            ("routing_changed","route_changed","route_total")) if cpu else (
            ("nll","nll_sum","n"),("acc","correct","n"),("rmse","logit_sse","logits"),("route","route_changed","routes"))
    out={}
    for field,num,den in fields:
        n=np.array([r[num] for r in q]);d=np.array([r[den] for r in q])
        x=np.r_[n.sum()/d.sum(),(draws@n)/(draws@d)]
        out[field]=np.sqrt(x) if num=="logit_sse" else x
    return out

def read_csv(path):
    with require(path).open(newline="") as f:return list(csv.DictReader(f))

@lru_cache(None)
def cost_tables():
    records=read_csv(R/"metal_cost.csv");wanted={(m,k,n) for m in MODELS for k in {*FROZEN,*challenger_names(m)} for n in SIZES}
    keys={(r["model"],r["arm"],int(r["messages"])) for r in records}
    if keys<wanted:raise Pending(f"cost table {len(keys)}/{len(wanted)} frozen/admitted workloads")
    need(keys==wanted and len(records)==len(keys),"cost sweep keys")
    bykey={(r["model"],r["arm"],int(r["messages"])):r for r in records}
    alloc={(x["model"],x["name"],x["messages"]):x for x in read(R/"metal_allocations.json")}
    trace={(x["model"],x["messages"]):x for x in read(R/"trace_counts.json")}
    need(set(alloc)==wanted and len(trace)==14,"allocation and actual expert trace coverage")
    from safetensors import safe_open
    for m in MODELS:
        with safe_open(str(trace_path(m,5)),framework="np") as f:ids=f.get_tensor("experts")
        e=64 if m=="olmoe" else 32;expert=set();senders=set();slot=groups=0;row=0
        while groups<max(SIZES):
            chosen=ids[row%len(ids)].astype(int);owner=chosen//(e//8)
            for sender in sorted(set(owner)-{row%8}):
                es=chosen[owner==sender];slot+=len(es);expert.update(es);senders.add(sender);groups+=1
                if groups in SIZES:
                    v=trace[m,groups];need((v["expert_slots"],v["positions"],v["unique_experts"],v["active_senders"])==
                        (slot,row+1,len(expert),len(senders)),(m,groups,"real routing multiplicities"))
                if groups==max(SIZES):break
            row+=1
    for (m,k,n),r in bykey.items():
        w=WIDTH[m];folder="challenger" if k.startswith("new_") else "metal"
        d=read(R/f"{folder}/{m}-{n:04}-{k}.json");timetables(d)
        expected_packet=formats(k,w);peak=d["components"]["path"]["gpu"]["p50_us"]
        base=bykey[m,"grouped_bf16",n];extra=peak-float(base["live_path_p50_us"]);saved=n*(formats("grouped_bf16",w)-expected_packet)
        state=banks(k)*7*(w+w//32)
        allocation=alloc[m,k,n];resident=allocation["resident_after_staging_B"];high=allocation["peak_live_MTLBuffer_B"]
        need(high>=resident==d["resident_buffer_bytes"] and high-resident==allocation["excess_during_constructor_B"],(m,k,n))
        count=trace[m,n];t=count["positions"];slot=count["expert_slots"];ex=count["unique_experts"]
        pred=bool(d.get("weight_bytes_per_endpoint_layer",d.get("two_endpoint_model_weight_buffers",0)))
        rk=0 if not pred or "mean" in k else (8 if "shared8" in k else 16 if "shared16" in k else 32)
        wbytes=1+2/64 if k=="new_int8" else 2
        mm=((n+t)*w*rk+2*n*w*rk+2*slot*rk*rk);bc=2*slot*(rk+w) if pred else 0
        fields=dict(setup_peak_live_buffer_B=high,transient_setup_extra_B=high-resident,resident_fixture_B=resident,
            shared_projection_matrix_MACs=mm,predictor_gate_bias_MACs=bc,selected_remote_expert_slots=slot,
            predictor_bytes_no_parameter_reuse=(mm+2*slot*w)*wbytes if pred else 0,
            predictor_unique_parameter_bytes_two_endpoints=2*(2*w*rk+ex*(w+rk*rk))*wbytes if pred else 0)
        for field,x in fields.items():close(float(r[field]),x,(k,field))
        for field,x in dict(live_path_p50_us=peak,live_path_p95_us=d["components"]["path"]["gpu"]["p95_us"],
                            incremental_path_us=extra,saved_B=saved,packet_B=expected_packet,
                            state_per_position_aggregate_B=state,state_512_aggregate_B=state*512,
                            logical_state_RW_B=n*2*banks(k)*(w+w//32),return_GBs=n*expected_packet/peak/1000).items():
            close(float(r[field]),x,(k,field))
        if saved and extra>0:close(float(r["break_even_serial_GBs"]),saved/extra/1000,k)
        else:need(not r["break_even_serial_GBs"],k)
        need(int(r["payload_B"])+int(r["params_B"])+int(r["header_B"])==expected_packet,k)
    scenarios=read_csv(R/"scenarios.csv")
    need(len(scenarios)==14*len(records),"scenario sweep")
    skeys=set()
    for s in scenarios:
        k=(s["model"],s["arm"],int(s["messages"]));x=bykey[k]
        bw=float(s["bandwidth_GBs"]);f=float(s["exposure"]);skeys.add((k,bw,f))
        close(float(s["elapsed_delta_us"]),float(x["incremental_path_us"])-f*float(x["saved_B"])/(1000*bw),k)
    need(len(skeys)==len(scenarios),"duplicate scenarios")
    return records

@lru_cache(None)
def plotting():
    spec=importlib.util.spec_from_file_location("phase5_plot_verification",HERE/"analysis.py")
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module

def compare_plot(render,rows,filename):
    """Rebuild from the *archived CSV rows* alone and compare exact decoded pixels."""
    from PIL import Image
    with tempfile.TemporaryDirectory() as td:
        tmp=Path(td);(tmp/"results").mkdir()
        for f in ("analysis.py","tables.py"):shutil.copyfile(HERE/f,tmp/f)
        (tmp/"input.json").write_text(json.dumps(rows,allow_nan=False))
        snippet="import analysis,json,sys; getattr(analysis,sys.argv[1])(json.load(open('input.json')))"
        subprocess.run([sys.executable,"-B","-c",snippet,render.__name__],cwd=tmp,check=True)
        if (tmp/"results/figure_key.md").exists():
            need((tmp/"results/figure_key.md").read_bytes()==require(R/"figure_key.md").read_bytes(),"figure legend order")
        with Image.open(tmp/"results"/filename) as generated,Image.open(require(R/filename)) as archived:
            pixel=generated.convert("RGBA").tobytes()
            need(generated.size==archived.size and pixel==archived.convert("RGBA").tobytes(),filename+" rendered pixel provenance")
            return dict(png_sha256=sha(R/filename),size=generated.size,rgba_sha256=hashlib.sha256(pixel).hexdigest())

def scalar(row):
    r={}
    for k,v in row.items():
        try:r[k]=int(v) if isinstance(v,str) and v.lstrip("+-").isdigit() else float(v)
        except (TypeError,ValueError):r[k]=v
    return r

def metal_cost():
    cost=cost_tables()
    return dict(rows=len(cost),scenarios=14*len(cost),tables={n:sha(R/n) for n in ("metal_cost.csv","scenarios.csv")},
                kernel_scaling_png=compare_plot(plotting().plot_kernel,[scalar(r) for r in cost],"kernel_scaling.png"))

def tables():
    analysis=plotting()
    cost=cost_tables();sources={};fg={}
    qrows=read_csv(R/"hybrid_quality.csv");frontier=read_csv(R/"frontier.csv");pSets=read(R/"pareto.json")
    need(len(qrows)==sum(len(metal_raw(m)) for m in MODELS),"hybrid quality row count")
    need(len(frontier)==len(qrows)-2,"frontier table")
    for m in MODELS:
        raw=metal_raw(m);draws=bootstrap_counts(51046)
        values={k:resamples(x[0],draws) for k,x in raw.items()}
        paired=read(R/f"{m}_paired.json")
        need((paired["seed"],paired["replicates"],paired["clusters"])==(51046,16000,48),"Metal pair design")
        need(set(paired["comparisons"])==set(raw),m)
        absolute=read(R/f"{m}_absolute.json");schedule=read(R/f"{m}_host_timing.json")
        need(absolute["seed"]==51046 and absolute["articles"]==48 and set(absolute["metrics"])==set(schedule)==set(raw),m)
        for k,(scores,ret,dis,extra,modes) in raw.items():
            mat=values[k];row=next(r for r in qrows if (r["model"],r["arm"])==(m,k))
            for f,x in dict(articles=48,targets=sum(r["n"] for r in scores),nll=mat["nll"][0],perplexity=math.exp(mat["nll"][0]),
                            return_B=ret,dispatch_B=dis,accuracy=mat["acc"][0],logit_rmse=mat["rmse"][0],route_change=mat["route"][0]).items():
                close(float(row[f]),x,(m,k,f))
            for f,x in extra.items():close(float(row[f]),x,(m,k,f))
            if len(modes)>1:
                need(all(row[f]=="" for f in ("p50_forward_batch_ms","p95_forward_batch_ms","scored_targets_per_host_second")),k)
            need(set(row["timing_mode"].split(" | "))==set(modes)==set(schedule[k]),k)
            for mode,fields in modes.items():
                for f,x in fields.items():close(schedule[k][mode][f],x,(m,k,mode,f))
            need(set(absolute["metrics"][k])=={"ppl","nll","acc","rmse","route"},(m,k,"absolute metric coverage"))
            for field,v in absolute["metrics"][k].items():
                x=np.exp(mat["nll"]) if field=="ppl" else mat[field]
                close([v["point"],*v["interval"]],[x[0],*np.percentile(x[1:],[2.5,97.5])],(m,k,field))
            comp=paired["comparisons"][k];need(set(comp)==set(raw)-{k},k)
            for j,stats in comp.items():
                need(set(stats)=={"ppl_ratio","nll","acc","rmse","route"},(m,k,j,"hybrid contrast coverage"))
                for met,v in stats.items():
                    diff=np.exp(mat["nll"]-values[j]["nll"]) if met=="ppl_ratio" else mat[met]-values[j][met]
                    close([v["point"],*v["interval"]],[diff[0],*np.percentile(diff[1:],[2.5,97.5])],(m,k,j,met))
            if k=="native":continue
            rowf=next(r for r in frontier if (r["model"],r["arm"])==(m,k))
            for z in (row,next(r for r in cost if (r["model"],r["arm"],r["messages"])==(m,k,"96"))):
                for f,v in z.items():need(rowf[f]==v,(m,k,f))
        rows=[scalar(r) for r in frontier if r["model"]==m]
        cols=dict(local_gpu=["nll","live_path_p50_us"],bytes_quality=["nll","packet_B"],resident_quality=["nll","weight_state_512_aggregate_MiB"],
                  full_local=["nll","live_path_p50_us","packet_B","weight_state_512_aggregate_MiB","resident_Metal_buffers_peak_B"])
        for role,cs in cols.items():
            expected={x["arm"] for x in rows}
            for x in rows:
                for y in rows:
                    if all(y[c]<=x[c] for c in cs) and any(y[c]<x[c] for c in cs):expected.discard(x["arm"]);break
            need(expected==set(pSets[m][role]),(m,role))
        matched=read(R/"matched_quality.json")[m]
        for ref in ("native","grouped_bf16","rotated_dual"):
            for mode in ("point","upper_two_sided_95"):
                eligible=[]
                for r in rows:
                    x=np.exp(values[r["arm"]]["nll"]-values[ref]["nll"])
                    if (x[0] if mode=="point" else np.percentile(x[1:],97.5))<=1.02:eligible.append(r)
                actual=matched[ref][mode]
                need(set(actual["eligible"])=={r["arm"] for r in eligible},(m,ref,mode))
                fastest=min(eligible,key=lambda r:r["live_path_p50_us"])["arm"] if eligible else None
                need(actual["least_local_median_us_arm"]==fastest,(m,ref,mode))
        for tag in ("paired","absolute","host_timing"):sources[m+"_"+tag+".json"]=sha(R/f"{m}_{tag}.json")
    fg["quality_cost.png"]=compare_plot(analysis.plot_quality,[scalar(r) for r in frontier],"quality_cost.png")
    sources.update({n:sha(R/n) for n in ("frontier.csv","hybrid_quality.csv","pareto.json","matched_quality.json")})
    with tempfile.TemporaryDirectory() as td:
        tmp=Path(td);(tmp/"results").mkdir()
        for file in ("analysis.py","tables.py"):shutil.copyfile(HERE/file,tmp/file)
        for file in ("hybrid_quality.csv","metal_cost.csv","olmoe_paired.json","granite_paired.json"):
            shutil.copyfile(R/file,tmp/"results"/file)
        subprocess.run([sys.executable,"-B",str(tmp/"tables.py")],check=True)
        need((tmp/"results/TABLES.md").read_bytes()==require(R/"TABLES.md").read_bytes(),"reader tables are stale")
    sources["TABLES.md"]=sha(R/"TABLES.md")
    return dict(cost_rows=len(cost),fresh_quality_rows=len(qrows),paired_draws=16000,table_hashes=sources,figures=fg)


def fused():
    folder=R/"fused";gate=read(folder/"parity.json");checked_files(HERE/"metal",gate["source_sha256"])
    need(gate["passed"] and len(gate["results"])==4,"fused parity")
    for r in gate["results"]:
        m=r["model"];w=WIDTH[m]
        for q in r["layers"]:
            n=q["messages"]
            need(q["packet_bytes"]==n*formats(r["candidate"],w)==q["equal_header_bytes"]+q["equal_code_bytes"]+q["equal_parameter_bytes"] and
                 q["equal_predictions_per_endpoint"]==q["equal_reconstructed_residual_elements"]==n*w and
                 q["parameter_sha256"]==sha(weight_file(m,"shared32",q["layer"])) and q["shuffled_arrival_exact"],(m,q["layer"]))
    from safetensors import safe_open
    import torch
    bytes_sum=revisits=packets=shapes=reps=0
    for m in MODELS:
        w=WIDTH[m];tr=read(folder/f"trajectory-{m}.json");need(tr["passed"] and tr["source_sha256"]==gate["source_sha256"] and
            tr["check_sha256"]==sha(HERE/"metal/fused_recheck.py"),m)
        for name,steps in tr["raw"].items():
            need(len(steps)==LAYERS[m],(m,name))
            for l,v in enumerate(steps):
                need(v["layer"]==l and v["packet_bytes"]==v["messages"]*formats(name,w),(m,name,l))
                with safe_open(str(trace_path(m,l)),framework="pt") as f:
                    for k,src in (("h","h"),("ids","experts"),("gates","gates"),("expert_outputs","raw")):
                        raw=f.get_slice(src)[:12].contiguous().view(torch.uint8).numpy().tobytes()
                        need(v["raw_input_hashes"][k]==hashlib.sha256(raw).hexdigest(),(m,name,l,k))
                packets+=v["messages"];bytes_sum+=v["packet_bytes"];revisits+=v["revisits"]
            for n in SIZES:
                z=read(folder/f"{m}-{n:04}-{name}.json")
                need(z["source_sha256"]==gate["source_sha256"] and z["final_packets_and_combined_equal"] and
                     z["state_bytes_per_path"]==banks(name)*7*z["tokens"]*(w+w//32) and z["eliminated_prediction_workspace_bytes"]==8*n*w and
                     z["eliminated_logical_prediction_read_write_bytes"]==16*n*w,(m,name,n))
                def paired(q,seed):
                    sides=q["samples"];a=np.array(sides["scalar"]["gpu"]["samples_us"]);b=np.array(sides["fused"]["gpu"]["samples_us"])
                    delta=b-a;draw=np.random.default_rng(seed).integers(len(a),size=(3000,len(a)))
                    expected=[np.median(delta),*np.percentile(np.median(delta[draw],axis=1),[2.5,97.5])]
                    actual=[q["paired_median_gpu_delta_us"],*q["paired_bootstrap_median_delta_95_us"]]
                    need(np.max(np.abs(np.array(actual)-expected))<.00012,(m,name,n,"fused paired intervals"))
                for i,component in enumerate(("path","sender_final_fit_pack_state","receiver_final_unpack_combine")):
                    paired(z["components"][component],50131+n+101*i)
                shapes+=1
                if n in (8,96,4096):
                    z=read(folder/f"repeat-{m}-{n:04}-{name}.json");paired(z["path"],510835+n);reps+=1
    s=read(folder/"summary.json")
    need((s["full_layer_remote_returns"],s["full_layer_packet_bytes"],s["full_layer_revisits"],s["timed_shapes"],s["second_burst_shapes"])==
         (packets,bytes_sum,revisits,shapes,reps),"fused totals")
    return dict(exact_recurrent_return_observations=packets,packet_bytes=bytes_sum,revisited= revisits,timed_cells=shapes,repeated_cells=reps)

def arc():
    arms={"native","grouped_bf16","rotated2","rotated_dual","shared32_single","wide3_cr","new_int8"}
    src=P4/"results/arc.json";tasks=read(src)["items"][:32];raw=defaultdict(list)
    for b in range(4):
        f=read(R/f"arc/batch{b:02}.json");need(f["manifest"]==sha(src) and f["runner_sha256"]==sha(HERE/"metal/arc.py"),b)
        need(f["implementation"]==read(HERE/"metal/staged-validation-olmoe.json")["implementation"],(b,"ARC full-model source binding"))
        need(set(f["arms"])==arms,(b,"planned ARC comparisons"))
        for key,answers in f["arms"].items():
            need(len(answers)==8,(b,key))
            for r,t in zip(answers,tasks[b*8:b*8+8]):
                need(r["id"]==t["id"] and r["gold"]==t["label"] and 0<=r["choice"]<len(t["choices"]) and np.isfinite(r["choice_nll"]) and r["choice_nll"]>=0,(b,key))
            raw[key].extend(answers)
    summary=read(R/"arc/summary.json");need(set(summary)==set(raw) and len(raw)==7,"ARC families")
    rng=np.random.default_rng(51046);idx=rng.integers(0,32,size=(16000,32))
    ref=np.array([r["choice"]==r["gold"] for r in raw["rotated2"]],int)
    for k,q in summary.items():
        rs=raw[k];correct=np.array([r["choice"]==r["gold"] for r in rs],int);dif=correct-ref
        need(q["questions"]==len(rs)==32 and q["correct"]==correct.sum(),k)
        close([q["mean_choice_nll"],q["delta_accuracy_vs_rotated"],*q["paired95"]],
              [np.mean([r["choice_nll"] for r in rs]),dif.mean(),*np.percentile(dif[idx].mean(1),[2.5,97.5])],k)
    return dict(questions=32,arms=len(raw),provenance="reused historical ARC-Challenge questions",summary_sha256=sha(R/"arc/summary.json"))

def resident_granite():
    meta=HERE/"metal";result={}
    for label in ("probe","run"):
        p=meta/f"resident-granite-{label}.json";d=read(p)
        if not d["passed"] and "failure" not in d:raise Pending(f"resident Granite MPS {label} in progress")
        need(d["passed"] and d["job"]==label and d["implementation_sha256"]==sha(meta/"resident_granite.py") and
             d["checkpoint_manifest_sha256"]==sha(P4/"granite_results/checkpoint.json") and d["dev_manifest"]==sha(P4/"results/dev.json"),p)
        checked_files(meta,d["codec_source_sha256"])
        need(d["layers"]==(1 if label=="probe" else 24) and len(d["documents"])==(1 if label=="probe" else 2),p)
        weight_layout=None
        if label=="run":
            from safetensors import safe_open
            from transformers import AutoTokenizer
            cache=CACHES["granite"];vocab=AutoTokenizer.from_pretrained(cache,local_files_only=True)
            old=read(P4/"results/dev.json")["items"][:2];corpus={z["id"]:vocab(z["text"],add_special_tokens=False)["input_ids"] for z in old}
            need(set(corpus)=={x["document"] for x in d["documents"]},p)
            total=duplicate=0
            for shard in cache.glob("model-*.safetensors"):
                with safe_open(str(shard),framework="np") as f:
                    for k in f.keys():
                        t=f.get_slice(k);need(t.get_dtype()=="BF16",k);size=2*math.prod(t.get_shape());total+=size
                        if k=="lm_head.weight":duplicate=size
            need(d["parameter_bytes"]==d["cpu_parameter_bytes"]==total-duplicate and duplicate>0 and
                 d["head_tied_during_inference"] and d["cpu_head_tied"],"Granite tied parameter count")
            expected_transfer=total-duplicate if d["head_tied_immediately_after_transfer"] else total
            need(d["bytes_immediately_after_transfer"]==expected_transfer,"Granite transfer alias and bytes")
            weight_layout=dict(during_inference="tied",immediate_transfer_delta_bytes=expected_transfer-(total-duplicate))
        for x in d["documents"]:
            num=x["numerical"];n=len(x["next_token_targets"])
            if label=="run":
                full=corpus[x["document"]];need(x["input_ids"]==full[:n] and x["next_token_targets"]==full[1:n+1],p)
            need(num["no_codec/mps"]["vs_native"]["max_abs"]==num["no_codec/mps"]["vs_native"]["changed_routes"]==0,p)
            grp=num["grouped_bf16/metal"]["vs_same_MPS_model_CPU_codec"]
            need(grp["max_abs"]==grp["changed_routes"]==0,p)
            for z in num.values():need(0<=z["correct"]<=n and np.isfinite(z["nll"]) and z["nll"]>=0,p)
            if label=="run":
                need(set(x["timing"])=={"native","no_codec","grouped_bf16","rotated2","shared32_single"},p)
                for arm,t in x["timing"].items():
                    samples=t["samples"];total=[z["total_ms"] for z in samples];pre=[z["ttft_ms"] for z in samples]
                    itl=[v for z in samples for v in z["itl_ms"]]
                    for tag,vals in (("ttft_ms",pre),("itl_ms",itl),("end_to_end_ms",total)):
                        close([t[tag+"_p50"],t[tag+"_p95"]],np.percentile(vals,[50,95]),(arm,tag))
                    need(min(total)>0 and len(samples)>=1 and len(t["warmup"])>=1,p)
                    for q in samples:
                        need(q["sampled_max_torch_mps_bytes"]>0 and q["sampled_max_driver_bytes"]>0 and len(q["generated"])==len(q["itl_ms"])+1,p)
                        if arm in FROZEN:need(q["return_payload_bytes"]>0 and q["return_payload_bytes"]%formats(arm,1024)==0 and q["Metal_codec_device_us"]>0,p)
                    close(t["generated_tokens_per_second"],len(samples[0]["generated"])*1000/np.median(total),arm)
        result[label]=dict(real_parameters=(label=="run"),weight_layout=weight_layout,model_parameter_bytes=d["parameter_bytes"],documents=len(d["documents"]),layers=d["layers"])
    published=require(R/"RESIDENT.md")
    with tempfile.TemporaryDirectory() as td:
        output=Path(td)/"RESIDENT.md"
        subprocess.run([sys.executable,"-B",str(meta/"resident_report.py"),"--input",str(meta/"resident-granite-run.json"),
                        "--output",str(output)],check=True,stdout=subprocess.DEVNULL)
        need(output.read_bytes()==published.read_bytes(),"resident reader report")
    result["reader_sha256"]=sha(published)
    return result

def generation_publication():
    # Verify both the reader-facing summary and the underlying independently
    # counted prefix lengths across the entire six-step greedy trajectory.
    products=read(R/"greedy_summary.json")
    by={(q["model"],q["arm"]):q for q in products}
    need(len(by)==len(products)==12,"published greedy arm list")
    for m in MODELS:
        g=read(R/f"hybrid/{m}/greedy.json")
        seq={(x["id"],x["name"],x["engine"]):x["generated"] for x in g["rows"]}
        ids=sorted({x[0] for x in seq})
        names={x[1] for x in seq if x[2]=="metal"}
        for k in names:
            q=by[m,k];matches=[];prefix=[]
            for ref in (k,"native"):
                pairs=[(seq[i,k,"metal"],seq[i,ref,"reference"]) for i in ids]
                matches.append(sum(a==b for x,y in pairs for a,b in zip(x,y)))
                prefix.append([sum(x[:n]==y[:n] for n in range(1,len(x)+1)) for x,y in pairs])
            need(q["own_reference_matching_tokens"]==matches[0] and q["own_reference_common_prefix"]==prefix[0] and
                 q["own_reference_exact_prompts"]==prefix[0].count(6) and q["native_matching_tokens"]==matches[1] and
                 q["native_common_prefix"]==prefix[1],(m,k))
    with tempfile.TemporaryDirectory() as td:
        folder=Path(td)
        for p in (HERE/"generation_report.py",HERE/"analysis.py",HERE/"tables.py",R/"arc/summary.json",
                  *(R/f"hybrid/{m}/greedy.json" for m in MODELS)):
            dst=folder/p.relative_to(HERE);dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(require(p),dst)
        subprocess.run([sys.executable,"-B",str(folder/"generation_report.py")],check=True,stdout=subprocess.DEVNULL)
        need((folder/"results/GENERATION.md").read_bytes()==require(R/"GENERATION.md").read_bytes(),"generation reader report")
        need(read(folder/"results/greedy_summary.json")==products,"generation summary keys/order")
    return dict(arms=len(by),per_arm_prompts=2,generated_tokens_per_prompt=6,
                summary_sha256=sha(R/"greedy_summary.json"),reader_sha256=sha(R/"GENERATION.md"))

def published_supplements():
    """Regenerate the numerical tables and figure pixels to isolated files."""
    from PIL import Image
    fused_dir=R/"fused";gate=read(fused_dir/"parity.json")
    sources=[HERE/"analysis.py",HERE/"tables.py"]
    specs=[
        (HERE/"variant_table.py",sources+list((R/"variants").glob("*.json"))+
         [A/f"results/{m}_dev_summary.json" for m in MODELS],["results/development_quality_cost.csv","results/PREDICTOR_COST.md"]),
        (HERE/"loopback_plot.py",sources+[HERE/f"dist/results/{n}/summary.json" for n in ("granite-live","granite-loopback-bench")],
         ["results/loopback_quality_time.csv","results/loopback_quality_time.png","results/LOOPBACK.md"]),
        (HERE/"metal/fused_summary.py",[HERE/"metal"/k for k in gate["source_sha256"]]+[HERE/"metal/fused_recheck.py"]+
         [j for j in fused_dir.glob("*.json") if j.name!="summary.json"],
         ["results/fused/summary.csv","results/fused/replication.csv","results/fused/summary.json","results/fused/fusion.png"])]
    outputs={}
    for script,inputs,names in specs:
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);(root/"results").mkdir()
            for f in [script,*inputs]:
                dst=root/f.relative_to(HERE);dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(require(f),dst)
            subprocess.run([sys.executable,"-B",str(root/script.relative_to(HERE))],cwd=root,check=True,stdout=subprocess.DEVNULL)
            for name in names:
                old=require(HERE/name);new=root/name
                if old.suffix==".png":
                    with Image.open(old) as a,Image.open(new) as b:
                        need(a.size==b.size and a.convert("RGBA").tobytes()==b.convert("RGBA").tobytes(),name)
                else:need(new.read_bytes()==old.read_bytes(),name)
                outputs[name]=sha(old)
    return outputs

SECTIONS=dict(generation_publication=generation_publication,published_supplements=published_supplements,fused=fused,arc=arc,resident_granite=resident_granite,prior=prior,checkpoints=checkpoints,metal=metal,cuda=cuda,gloo=gloo,development=development,fresh=fresh,metal_cost=metal_cost,staged_semantics=staged_semantics,
              cpu_validation=cpu_validation,hybrid=hybrid,tables=tables)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--section",nargs="+",choices=SECTIONS,help="Default runs every section.")
    parser.add_argument("--output",type=Path,help="Write even an explicitly incomplete snapshot here. Scoped runs otherwise only print.")
    parser.add_argument("--require-complete",action="store_true",help="Exit 2 if required evidence is still pending.")
    args=parser.parse_args();results={};sections=args.section or list(SECTIONS)
    for name in sections:
        try:results[name]=dict(status="passed",details=SECTIONS[name]())
        except Pending as err:results[name]=dict(status="pending",reason=str(err))
        except Exception as err:results[name]=dict(status="failed",error=type(err).__name__,reason=str(err))
        print(name,results[name]["status"],results[name].get("reason",""),flush=True)
    states=Counter(r["status"] for r in results.values())
    all_requested_passed=states["passed"]==len(sections)
    complete=all_requested_passed and set(sections)==set(SECTIONS)
    summary=dict(complete=complete,all_requested_passed=all_requested_passed,sections=results,
                verifier_sha256=sha(Path(__file__).resolve()),
                scope="Local provenance, frozen numerical records, measured Metal and CPU/Gloo, and reproducible article aggregation. Hardware-specific optional results are labeled separately.")
    output=args.output or (R/"verification.json" if complete else None)
    if output:
        output.parent.mkdir(parents=True,exist_ok=True)
        with tempfile.NamedTemporaryFile(mode="w",dir=output.parent,delete=False) as f:
            json.dump(summary,f,indent=2,allow_nan=False);f.write("\n");path=Path(f.name)
        path.replace(output)
    if states["failed"]:raise SystemExit(1)
    if states["pending"] and args.require_complete:raise SystemExit(2)

if __name__=="__main__":main()

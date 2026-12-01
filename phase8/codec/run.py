"""Resume a fixed list of article-level MoE inference experiments in disjoint atomic batches."""
import argparse
import fcntl
import hashlib
import json
import math
from pathlib import Path
import tempfile
from time import perf_counter

import torch

from live import HERE,ROOT,baselines,prior,score


def sha(p):
    with Path(p).open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()


def read(p):return json.loads(Path(p).read_text())


def write(p,data):
    p.parent.mkdir(exist_ok=True,parents=True)
    with tempfile.NamedTemporaryFile("w",dir=p.parent,delete=False) as f:
        json.dump(data,f,allow_nan=False,separators=(",",":"));f.write("\n")
    Path(f.name).replace(p)


def inputs():
    loc=HERE/"dev"
    base=ROOT/"phase6/sideinfo/results"
    ol=prior.shared.read(ROOT/"phase4/results/dev.json")["items"][:12]
    gr=[r for i in range(3) for r in read(base/f"granite-dev-{i}.json")["items"]]
    entries=[dict(id=r["id"],cluster=r["cluster"],ids=r["ids"],granite_ids=g["ids"]) for r,g in zip(ol,gr)]
    assert len(entries)==12 and [r["id"] for r in ol]==[d["id"] for d in gr]
    for name,data in [("articles.json",dict(items=entries))]+[(m+"-baselines.json",baselines(m)) for m in ("olmoe","granite")]:
        p=loc/name
        if p.exists():assert read(p)==data
        else:write(p,data)


def check_dev(model,j,rows):
    old=read(ROOT/"phase6/sideinfo/results"/(("" if model=="olmoe" else "granite-")+f"dev-{j}.json"))["rows"]
    matched=read(ROOT/"phase7/mechanism/matched"/model/f"batch{j:02d}.json")["rows"]
    for name in ("bf16_grouped","fp8_fp8","fp8_ordinary4","fp8_pred4"):
        ref=matched[name]
        if name in ("bf16_grouped","fp8_fp8"):
            for one,archived in zip(rows[name],old[name]["items"]):
                # Phase 6 uses native BF16 as its route reference. Only absolute endpoints agree.
                for k in ("id","tokens","nll_sum","correct","dispatch_bytes","return_bytes","messages"):
                    assert one[k]==archived[k],(j,model,name,k,one[k],archived[k])
        for one,archived in zip(rows[name],ref):
            for k in ("id","tokens","nll_sum","correct","route_changed","dispatch_bytes","return_bytes","messages"):
                assert one[k]==archived[k],(j,model,name,k,one[k],archived[k])


def capture_files(directory,i,streams):
    from safetensors.torch import save_file
    records={}
    for name,v in streams.items():
        p=directory/f"batch{i:05d}-{name}.safetensors";p.parent.mkdir(parents=True,exist_ok=True)
        tensors={f"{layer:02d}.{k}":t.contiguous() for layer,a in v.values.items() for k,t in a.items() if isinstance(t,torch.Tensor)}
        t=p.with_suffix(".tmp");save_file(tensors,str(t));t.replace(p)
        records[p.name]=sha(p)
    return records


def scorer_sources(model,schedules):
    files = [HERE/"run.py",HERE/"live.py",HERE/"packets.py"]
    if any(l["return"]=="fixed4" for method in schedules.values() for l in method):
        d=ROOT/"phase8/schedules"
        files.extend([d/"fixed.py",d/"fixed_wire.cpp",d/"tables.py",d/"results"/(model+"_tables.json")])
    return {str(p.relative_to(ROOT)):sha(p) for p in files}


def original_baseline_signature():
    return {str((HERE/name).relative_to(ROOT)):sha(HERE/"stage1_sources"/(name+".src"))
            for name in ("run.py","live.py","packets.py")}


def run(a):
    inputs() if a.stage=="dev" else None
    docs=read(a.docs)
    if isinstance(docs,dict):docs=docs["items"]
    schedules=read(a.methods)
    sources=scorer_sources(a.model,schedules)
    doc_hash=sha(a.docs);methods_hash=sha(a.methods)
    control_doc=doc_hash==sha(HERE/"dev/articles.json")
    if a.stage=="dev" and not control_doc:raise ValueError("Development scorer accepts only the 12 historical development titles")
    if a.stage!="dev":
        if not a.release:raise ValueError("Fresh scoring requires a frozen release")
        lock=read(a.release)
        expected_sources=lock["scorer_per_model"][a.model] if "scorer_per_model" in lock else lock["scorer"]
        assert expected_sources==sources and lock["inputs"][a.model]=={"docs_sha256":doc_hash,"methods_sha256":methods_hash}
        assert lock.get("stage",a.stage)==a.stage and not control_doc
    items=[dict(id=d["id"],cluster=d["cluster"],ids=d["ids"] if a.model=="olmoe" else d["granite_ids"]) for d in docs]
    assert len({d["id"] for d in items})==len(items) and all(len(d["ids"])>=2 for d in items)
    a.output.mkdir(parents=True,exist_ok=True)
    nb=math.ceil(len(items)/a.batch_size);stop=nb if a.end is None else a.end
    if not (0<=a.start<stop<=nb and a.stride>=1 and a.threads>=1):raise ValueError("Invalid batch bounds")
    net=None
    for i in range(a.start,stop,a.stride):
        p=a.output/f"batch{i:05d}.json"
        lockname=hashlib.sha256(str(p.resolve()).encode()).hexdigest()
        with (Path(tempfile.gettempdir())/f"rect8-{lockname}.lock").open("a") as f:
            fcntl.flock(f,fcntl.LOCK_EX)
            sub=items[i*a.batch_size:(i+1)*a.batch_size]
            identity=dict(stage=a.stage,model=a.model,sources=sources,docs_sha256=doc_hash,methods_sha256=methods_hash,
                          release_sha256=sha(a.release) if a.release else None,batch=i,batch_size=a.batch_size,ids=[d["id"] for d in sub])
            if p.exists():
                record=read(p)
                saved=record["identity"]
                if (a.stage=="dev" and schedules==baselines(a.model) and record.get("controls_compared_exactly")==4
                        and saved["sources"]==original_baseline_signature()):
                    assert (saved | {"sources":sources})==identity
                else:
                    assert saved==identity
                assert set(record["arms"])==set(schedules)
                assert all([r["id"] for r in cohort]==identity["ids"] for cohort in record["arms"].values())
                if a.captures:
                    assert record["captures"] and all(sha(a.captures/k)==v for k,v in record["captures"].items())
                continue
            if net is None:net=prior.load(a.model,a.threads)
            start=perf_counter()
            rows,tag,streams=score(net,a.model,sub,schedules,save_captures=a.captures is not None)
            is_baseline=a.stage=="dev" and schedules==baselines(a.model) and a.batch_size==4
            if is_baseline:check_dev(a.model,i,rows)
            files=capture_files(a.captures,i,streams) if a.captures else {}
            write(p,dict(identity=identity,input_batch_tag=tag,arms=rows,method_names=list(schedules),captures=files,
                         controls_compared_exactly=4 if is_baseline else 0,seconds=perf_counter()-start))
            print(a.model,a.stage,i,len(sub),len(rows),flush=True)


if __name__=="__main__":
    import sys
    if sys.argv[1:]==["--prepare-development"]:
        inputs();sys.exit(0)
    ap=argparse.ArgumentParser()
    ap.add_argument("--model",choices=["olmoe","granite"],required=True)
    ap.add_argument("--stage",choices=["dev","confirm","robust"],required=True)
    for k in ["docs","methods","output"]:ap.add_argument("--"+k,type=Path,required=True)
    ap.add_argument("--release",type=Path);ap.add_argument("--captures",type=Path)
    ap.add_argument("--batch-size",type=int,default=8);ap.add_argument("--threads",type=int,default=2)
    ap.add_argument("--start","--first",type=int,default=0);ap.add_argument("--end","--last",type=int)
    ap.add_argument("--stride",type=int,default=1)
    a=ap.parse_args()
    if a.captures and a.stage!="dev":ap.error("Raw activation traces are development-only")
    run(a)

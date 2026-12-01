"""Conditional one-device replication of a prospectively selected complete communication protocol."""
import argparse
import hashlib
import json
import sys
from pathlib import Path
from time import monotonic, time

import numpy as np
import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
from transformers.dynamic_module_utils import get_class_from_dynamic_module
from safetensors.torch import load_file

from operator7 import HERE, ROOT, Intervention, prior


def read(p):
    return json.loads(p.read_text())


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def fitted_weights(model,fit_ids,dest,identity,rank):
    from safetensors.torch import save_file
    binding=dest/"calibration.json"
    if not binding.exists():
        traces={}
        for x in fit_ids:
            gold=prior.forward(model,x)
            capture=prior.Pass("instrumented",captures=traces)
            assert torch.equal(gold,prior.forward(model,x,capture))
        weights={}
        for l,v in sorted(traces.items()):
            p=dest/f"projection-{l:02d}.safetensors"
            save_file(prior.calibrate(v,rank,l,model.config.n_routed_experts),str(p))
            weights[p.name]=digest(p)
        prior.save(binding,dict(identity=identity,weights=weights))
    manifest=read(binding)
    assert manifest["identity"]==identity and all(digest(dest/k)==v for k,v in manifest["weights"].items())
    return {int(Path(k).stem.split("-")[1]):load_file(str(dest/k)) for k in manifest["weights"]}


def parity(model,x):
    routes=[]
    from contextlib import ExitStack
    with ExitStack() as handlers:
        for l in model.model.layers:
            if hasattr(l.mlp,"moe_infer"):
                handlers.callback(l.mlp.gate.register_forward_hook(lambda m,i,o: routes.append(o[0].cpu().clone())).remove)
        y=prior.forward(model,x)
    observed=prior.Pass("instrumented")
    assert torch.equal(y,prior.forward(model,x,observed))
    assert len(routes)==len(observed.routes) and all(torch.equal(a,b) for a,b in zip(routes,observed.routes))
    return y,routes


def record(y,base,labels,routes,base_routes,run):
    y,base=y[0,:-1].double(),base[0,:-1].double()
    delta=y-base
    changed=sum(int((a.sort(-1).values!=b.sort(-1).values).any(-1).sum()) for a,b in zip(routes,base_routes))
    return dict(n=len(labels),nll_sum=float(torch.nn.functional.cross_entropy(y,labels,reduction="sum")),
                correct=int((y.argmax(1)==labels).sum()),logit_sse=float(delta.square().sum()),logit_elements=delta.numel(),
                routes=sum(len(r) for r in base_routes),route_changed=changed,
                dispatch_bytes=run.dispatch_bytes if run else 0,return_bytes=run.return_bytes if run else 0,
                messages=run.messages if run else 0,remote_slots=run.slots if run else 0,
                ledger_allocation=run.state.nbytes if run and run.state else 0,
                max_endpoint_error=run.mismatch if run else 0)


def probe_model(cfg,modeldir):
    cfg.hidden_size=256
    cfg.num_hidden_layers=3
    cfg.intermediate_size=64
    cfg.moe_intermediate_size=32
    cfg.num_attention_heads=cfg.num_key_value_heads=2
    cfg.kv_lora_rank=32
    cfg.qk_nope_head_dim=cfg.qk_rope_head_dim=cfg.v_head_dim=16
    cfg.vocab_size=320
    cls=get_class_from_dynamic_module("modeling_deepseek.DeepseekV2ForCausalLM",str(modeldir),local_files_only=True)
    torch.manual_seed(73219)
    return cls(cfg).bfloat16().eval()


@torch.inference_mode()
def main(a):
    tiny=a.probe
    deadline=a.deadline if a.deadline is not None else time()+a.max_minutes*60
    if not tiny and time()>=deadline:raise SystemExit("Session window elapsed before loading")
    torch.set_num_threads(a.cpu_threads)
    prior.validate(a.checkpoint,not tiny)
    cfg=AutoConfig.from_pretrained(a.checkpoint,local_files_only=True,trust_remote_code=True)
    cfg._attn_implementation='eager'
    expected=(2048,27,1,64,6,2,1408)
    assert (cfg.hidden_size,cfg.num_hidden_layers,cfg.first_k_dense_replace,cfg.n_routed_experts,cfg.num_experts_per_tok,cfg.n_shared_experts,cfg.moe_intermediate_size)==expected
    source={str(p.relative_to(ROOT)):digest(p) for p in (Path(__file__).resolve(),HERE/"operator7.py",ROOT/"phase6/deepseek/experiment.py",ROOT/"phase6/deepseek/manifest.json",ROOT/"phase4/wire4.py",ROOT/"phase3/codec.py",ROOT/"phase3/offset.py",ROOT/"phase6/sideinfo/protocol.py")}
    sys.path.insert(0,str(HERE.parent))
    from historical import verify
    previous_release=verify()
    source["phase7/historical.py"]=digest(HERE.parent/"historical.py")
    a.output.mkdir(exist_ok=True,parents=True)
    if tiny:
        model=probe_model(cfg,a.checkpoint)
        gen=torch.Generator().manual_seed(73160)
        fit_ids=[torch.randint(0,cfg.vocab_size,(1,32),generator=gen) for _ in range(3)]
        articles=[(str(i),torch.randint(0,cfg.vocab_size,(1,16),generator=gen)) for i in range(2)]
        arms=["fp8_fp8"]+[f"fp8_{k}{b}" for b in (4,3) for k in ("ordinary","cr","pred","pred_cr")]
        identity=dict(probe=True,source=source,revision=prior.META["revision"])
    else:
        from selection import specification
        args=specification(a.design,a.decision,a.panel)
        articles=args["items"]
        arms=args["arms"]
        if not torch.cuda.is_available():raise ValueError("Pretrained run requires the allocated GPU")
        torch.cuda.set_device(0)
        torch.backends.cuda.matmul.allow_tf32=False
        gpu=torch.cuda.get_device_properties(0)
        if not torch.cuda.is_bf16_supported() or gpu.total_memory<44*2**30:raise ValueError("Select a BF16-capable 48–80 GB device")
        identity=dict(probe=False,source=source|{str((HERE/"selection.py").relative_to(ROOT)):digest(HERE/"selection.py")},
                      revision=prior.META["revision"],checkpoint=digest(ROOT/"phase6/deepseek/manifest.json"),
                      design=digest(a.design),decision=digest(a.decision),panel=digest(a.panel),arms=arms,
                      gpu_name=gpu.name,torch=str(torch.__version__),cuda=torch.version.cuda,cpu_threads=a.cpu_threads,
                      fit=digest(ROOT/"phase4/results/fit.json"))
        model=AutoModelForCausalLM.from_pretrained(a.checkpoint,config=cfg,torch_dtype=torch.bfloat16,trust_remote_code=True,
                        local_files_only=True,low_cpu_mem_usage=True).eval().to("cuda:0")
        tok=AutoTokenizer.from_pretrained(a.checkpoint,local_files_only=True,trust_remote_code=False)
        def tokenize(d):
            return tok(d["text"],add_special_tokens=False,return_tensors="pt").input_ids
        fit=read(ROOT/"phase4/results/fit.json")["items"]
        assert not {d["cluster"] for d in fit}&{d["cluster"] for d in articles}
        fit_ids=[tokenize(d).to("cuda:0") for d in fit]
        articles=[(d["id"],tokenize(d)) for d in articles]
    identity["historical"]=previous_release
    manifest=a.output/"identity.json"
    if manifest.exists():assert read(manifest)==identity
    else:prior.save(manifest,identity)
    weights=fitted_weights(model,fit_ids,a.output,identity,8 if tiny else 32) if any("pred" in k for k in arms) else {}
    calibrated=digest(a.output/"calibration.json") if weights else None
    rows=[]
    timings=[]
    for j,(tag,doc) in enumerate(articles):
        file=a.output/"articles"/f"{j:05d}.json"
        if file.exists():
            row=read(file)
            assert row["calibration_sha256"]==calibrated
            assert row["id"]==tag and row["identity"]==digest(manifest) and list(row["methods"])==["native",*arms]
        else:
            if not tiny and (time()>=deadline or len(timings)==3 and
                    time()+np.quantile(timings,.75)*sum(not (a.output/"articles"/f"{i:05d}.json").is_file() for i in range(j,len(articles)))>deadline):
                prior.save(a.output/"time_screen.json",dict(article_index=j,completed_new=len(timings),elapsed_article_seconds=timings,
                           remaining_articles=sum(not (a.output/"articles"/f"{i:05d}.json").is_file() for i in range(j,len(articles))),
                           remaining_seconds=deadline-time(),complete=False))
                raise SystemExit("Measured work exceeds the supplied session window. Per-article files are durable. Stop the allocation.")
            t=monotonic()
            x=doc.to(model.device)
            base,base_routes=parity(model,x)
            labels=doc[0,1:]
            assert len(labels)>0
            result={"native":record(base,base,labels,base_routes,base_routes,None)}
            for k in arms:
                run=Intervention(k,weights)
                out=prior.forward(model,x,run)
                r=record(out,base,labels,run.routes,base_routes,run)
                assert r["dispatch_bytes"]==r["messages"]*(16+cfg.hidden_size+2*(cfg.hidden_size//128))+5*r["remote_slots"]
                rate=(16+cfg.hidden_size+2*(cfg.hidden_size//128) if not run.bits else 16+cfg.hidden_size*run.bits//8+4*(cfg.hidden_size//64))
                assert r["return_bytes"]==r["messages"]*rate and r["max_endpoint_error"]==0
                result[k]=r
            timings.append(monotonic()-t)
            row=dict(id=tag,identity=digest(manifest),calibration_sha256=calibrated,native_exact=True,methods=result,seconds=timings[-1])
            prior.save(file,row)
        rows.append(row)
    complete=dict(scope="random pinned-class smoke" if tiny else "pretrained BF16 one GPU eight virtual owners",
                  identity=digest(manifest),calibration_sha256=calibrated,article_files={f"{i:05d}.json":digest(a.output/"articles"/f"{i:05d}.json") for i in range(len(rows))},
                  n=len(rows),targets=sum(r["methods"]["native"]["n"] for r in rows),methods=arms,
                  peak_torch_B=None if tiny else torch.cuda.max_memory_allocated(),source=source)
    prior.save(a.output/"complete.json",complete)
    print(complete["scope"],complete["n"],complete["targets"],flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--probe",action="store_true")
    for k in ("checkpoint","output"):p.add_argument("--"+k,type=Path,required=True)
    for k in ("design","decision","panel"):p.add_argument("--"+k,type=Path)
    p.add_argument("--max-minutes",type=float,default=180.)
    p.add_argument("--deadline",type=float,help="Absolute Unix deadline shared with the one-command launcher")
    p.add_argument("--cpu-threads",type=int,default=2)
    args=p.parse_args()
    if args.max_minutes<=0 or args.cpu_threads<1:p.error("Need a positive time window and CPU threads")
    main(args)

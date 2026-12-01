"""Real-checkpoint quality, frozen CPU codec and independent sender/receiver predictions."""
import argparse
from dataclasses import asdict, replace
from pathlib import Path
import sys
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.dont_write_bytecode=True
sys.path.insert(0,str(ROOT/"phase5/metal"))
import staged
from model import (runner,read,save,filehash,seed_model,CACHE4,granite_load,AutoTokenizer,GRANITE_CACHE,
                   State4,torch,parts4,native)
from study4 import wide,fitted,rotated,dual,cr,single,grouped
from environment4 import locked

def predictive(a,history=False):
    return replace(single(a,.3) if history else a,prediction="shared32")

fine3=replace(fitted,bits=3)
fine4=replace(fitted,bits=4)
ARMS={"native":native,"grouped_bf16":grouped,"rotated2":rotated,"predictive2":predictive(fitted,True),
      "ordinary3":wide,"dual3":dual(wide),"temporal3":cr(wide),"stateless3":predictive(wide),
      "predictive3":predictive(wide,True),"fit3":fine3,"fitpredict3":predictive(fine3,True),
      "fit4":fine4,"fitpredict4":predictive(fine4,True)}
FIRST=["native","ordinary3","dual3","temporal3","stateless3","predictive3"]
SECOND=["native","fit3","fitpredict3","fit4","fitpredict4"]
METRICS=("remote","encoded_bytes","payload","scales","header","base_dispatch","state_traffic",
         "direct_sse","source_sse","endpoint_disagreement_sse")
def digest():
    return {n:filehash(HERE/n) for n in ("run_quality.py","PROTOCOL.md")}

def paths(model,stage):
    root=HERE/"results"/model
    return root/stage,(ROOT/"phase4/results/dev.json" if stage=="dev" else root/"confirmation_inputs.json")

def model_docs(model,path):
    docs=read(path)["items"]
    if model=="granite":
        tok=AutoTokenizer.from_pretrained(GRANITE_CACHE,local_files_only=True)
        docs=[dict(d,ids=tok(d["text"],add_special_tokens=False)["input_ids"]) for d in docs]
    return docs

@torch.inference_mode()
def batch_run(net,model,docs,arms,dest,b,manifest_digest):
    tag=digest();prefix=f"batch{b:03}"
    batch=runner.Batch(net,docs,dest);todo=[]
    for k in arms:
        p=dest/(prefix+"-"+k+".json")
        if p.exists():
            prev=read(p)
            assert prev["inputs_sha256"]==manifest_digest and prev["batch_sha256"]==batch.tag and prev["arm"]==asdict(ARMS[k]) and prev["implementation"]==tag
        else:todo.append(k)
    if not todo:return
    keys=list(dict.fromkeys(["native",*todo]))
    states={}
    def factory(name,engine,arch,mask,dev):
        states[name]=State4(ARMS[name],mask)
        return states[name]
    with patch.object(staged,"engine_state",factory):
        jobs=[(k,"native" if k=="native" else "reference") for k in keys]
        for name,_,y,rt,_ in staged.layer_major(net,model,jobs,batch.ids,batch.mask,None):
            if name=="native":ref=(y,rt)
            assert torch.equal(rt[0][batch.mask],ref[1][0][batch.mask]),("first router",name)
            scores=staged.metrics(y,rt,ref,docs,batch)
            st=states.pop(name)
            for i,(d,r) in enumerate(zip(docs,scores)):
                r.update(id=d["id"],cluster=d["cluster"])
                if st.layers:
                    r["cost"]={k:sum(float(l[k][i]) for l in st.layers) for k in METRICS}
                    c=r["cost"]; width=net.config.hidden_size;parts=parts4(ARMS[name],width)
                    assert c["remote"]*sum(parts)==c["encoded_bytes"]==sum(c[k] for k in ("payload","scales","header"))
                    assert c["endpoint_disagreement_sse"]==0
            p=dest/(prefix+"-"+name+".json")
            result=dict(model=model,name=name,arm=asdict(ARMS[name]),rows=scores,
                        inputs_sha256=manifest_digest,batch_sha256=batch.tag,implementation=tag,
                        state_bytes=st.state_bytes,padded_positions=batch.ids.numel())
            locked(p,result)
            print(model,prefix,name,round(sum(r["nll_sum"] for r in scores)/sum(r["n"] for r in scores),5),flush=True)

def run(model,stage,round_,threads,start,limit):
    dest,manifest=paths(model,stage)
    docs=model_docs(model,manifest)
    if stage=="dev":
        arms=FIRST if round_==1 else SECOND
        if round_==2:
            from plan_quality import qualifies3
            if qualifies3(model):print("All wide predictive arms passed development gate; skip four bits");return
    else:
        plan=read(HERE/"results"/"freeze.json")
        assert read(manifest)["freeze"]==filehash(HERE/"results/freeze.json")
        assert plan["scorer"]==digest() and plan["protocol"]==filehash(HERE/"PROTOCOL.md")
        assert len(docs)==plan["models"][model]["n"]
        arms=plan["models"][model]["arms"]
    bs=12 if stage=="dev" else 8
    net=granite_load() if model=="granite" else seed_model(CACHE4)
    torch.set_num_threads(threads)
    for i in range(start,min((len(docs)+bs-1)//bs,limit if limit is not None else len(docs))):
        batch_run(net,model,docs[i*bs:(i+1)*bs],arms,dest,i,filehash(manifest))

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("model",choices=["olmoe","granite"]);p.add_argument("stage",choices=["dev","confirmation"])
    p.add_argument("--round",type=int,choices=[1,2],default=1);p.add_argument("--threads",type=int,default=2)
    p.add_argument("--start",type=int,default=0);p.add_argument("--end",type=int);v=p.parse_args()
    run(v.model,v.stage,v.round,v.threads,v.start,v.end)

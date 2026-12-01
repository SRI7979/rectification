"""Before confirmation, replay sealed development controls and both complete factorials."""
import argparse
import json
from pathlib import Path
from time import perf_counter

from model import HERE,ROOT,GROUPED,JOINT,METHODS,load,score,bytes_per_return,shared


def run(model,threads):
    base=ROOT/"phase6/sideinfo/results"
    if model=="olmoe":
        archived=base/"dev-0.json"
        docs=[{k:d[k] for k in ("id","cluster","ids")} for d in shared.read(ROOT/"phase4/results/dev.json")["items"][:4]]
    else:
        archived=base/"granite-dev-0.json"
        docs=shared.read(archived)["items"]
    previous=shared.read(archived)["rows"]
    net=load(model,threads)
    start=perf_counter()
    values,tag=score(net,model,docs,list(METHODS.values()))
    for m in [GROUPED,JOINT]:
        for row,old in zip(values[m.name],previous[m.name]["items"]):
            for key in ("id","cluster","tokens","correct","nll_sum","dispatch_bytes","return_bytes","messages"):
                assert row[key]==old[key],(model,m.name,key,row[key],old[key])
    baseline=sum(r["return_bytes"]+r["dispatch_bytes"] for r in values[JOINT.name])
    results={}
    for m in METHODS.values():
        docs_for_arm=values[m.name]
        total=sum(r["return_bytes"]+r["dispatch_bytes"] for r in docs_for_arm)
        width=net.config.hidden_size
        pitch=sum(bytes_per_return(m,width))
        if m.bits:
            assert pitch==16+width*m.bits//8+4*(width//64)
            assert total < baseline
        results[m.name]=dict(messages=sum(r["messages"] for r in docs_for_arm),bytes=total,return_stride=pitch,
                             fraction_of_joint=total/baseline,largest_disagreement=max(max(r["layers"]["mismatch_sse"]) for r in docs_for_arm))
    output=dict(scope="preexisting development control and coding checks",model=model,source_sha256=shared.filehash(HERE/"model.py"),
                verifier_sha256=shared.filehash(__file__),phase6_sha256=shared.filehash(archived),input_tag=tag,articles=len(docs),
                targets=sum(r["tokens"] for r in values[JOINT.name]),elapsed_seconds=perf_counter()-start,
                exact_agreement=["grouped_and_joint_nll","grouped_and_joint_accuracy","grouped_and_joint_bytes","grouped_and_joint_messages"],
                methods=results,passed=True)
    shared.write(HERE/"checks"/(model+".json"),output)
    print(json.dumps(output,indent=2))

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("model",choices=["olmoe","granite"]);p.add_argument("--threads",type=int,default=2)
    a=p.parse_args();run(a.model,a.threads)

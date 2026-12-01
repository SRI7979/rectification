"""Greedy full-prefix comparisons, sharing model pages for independent equal-prefix jobs."""
from collections import defaultdict
from staged import layer_major,sources,plan_ready
from model import *
@torch.inference_mode()
def main(model):
    src=HERE.parent/"inputs/validation.json";docs=read(src)["items"][:2]
    plan_ready(model);gate=read(HERE/f"staged-validation-{model}.json")
    assert gate["passed"] and gate["implementation"]==sources()[1]
    target=HERE.parent/"results/hybrid"/model/"greedy.json"
    hashes=sources()[1]|{"greedy.py":filehash(HERE/"greedy.py")}
    if target.exists():
        prior=read(target);assert prior["inputs"]==filehash(src) and prior["implementation"]==hashes and len(prior["rows"])==26
        return
    net=granite_load() if model=="granite" else seed_model(CACHE4)
    tok=AutoTokenizer.from_pretrained(GRANITE_CACHE if model=="granite" else CACHE4,local_files_only=True)
    torch.set_num_threads(2);dev=ExtendedDevice(["variants.metal","mean.metal"])
    inp=[(tok(x["text"],add_special_tokens=False)["input_ids"] if model=="granite" else x["ids"])[:24] for x in docs]
    methods=("native","grouped_bf16","rotated2","rotated_dual","shared32_plain","shared32_single","wide3_cr")
    jobs=[(k,e) for k in methods for e in (["native"] if k=="native" else ["reference","metal"])]
    seq={j:[list(s) for s in inp] for j in jobs};times={j:[] for j in jobs}
    for stepindex in range(6):
        same=defaultdict(list)
        for j in jobs:same[tuple(tuple(s) for s in seq[j])].append(j)
        for seqkey,subset in same.items():
            items=[dict(ids=list(s)) for s in seqkey];batch=runner.Batch(net,items,HERE)
            for name,engine,y,_,tm in layer_major(net,model,subset,batch.ids,batch.mask,dev):
                j=(name,engine)
                for i,s in enumerate(seqkey):seq[j][i].append(int(y[i,len(s)-1].argmax()))
                times[j].append(dict(full_ms=tm["full_ms"],gpu_path_us=tm["gpu_path_us"],timing_mode="active interleaved two-prompt full-prefix recomputation"))
        print(model,"greedy step",stepindex+1,"distinct prefix batches",len(same),flush=True)
    rows=[dict(id=x["id"],name=name,engine="reference" if e=="native" else e,
               generated=seq[name,e][i][len(inp[i]):],times=times[name,e]) for i,x in enumerate(docs) for name,e in jobs]
    save(target,dict(inputs=filehash(src),implementation=hashes,
          batch=2,initial_prompt_tokens=[len(s) for s in inp],rows=rows))
    dev.close()
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("model",choices=["olmoe","granite"]);a=p.parse_args();main(a.model)

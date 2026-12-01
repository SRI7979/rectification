"""Frozen multiple-choice diagnostic on an archived ARC-Challenge evaluation prefix."""
from model import *
import fcntl
from staged import layer_major,sources,plan_ready
@torch.inference_mode()
def main():
    src=P4/"results/arc.json";docs=read(src)["items"][:32];dest=HERE.parent/"results/arc"
    assert len(set(d["id"] for d in docs))==32
    plan_ready("olmoe")
    dependencies=sources()[1];gate=read(HERE/"staged-validation-olmoe.json")
    assert gate["passed"] and gate["implementation"]==dependencies
    if (dest/"summary.json").exists():
        for i in range(4):
            prior=read(dest/f"batch{i:02}.json");assert prior["manifest"]==filehash(src) and prior["runner_sha256"]==filehash(HERE/"arc.py") and prior["implementation"]==dependencies
        return
    net=seed_model(CACHE4);torch.set_num_threads(2);dev=ExtendedDevice(["variants.metal","mean.metal"])
    for b in range(0,len(docs),8):
        chunk=docs[b:b+8];batch=runner.Batch(net,chunk,dest);by={}
        batchpath=dest/f"batch{b//8:02}.json"
        if batchpath.exists():
            cached=read(batchpath)
            assert cached["manifest"]==filehash(src) and cached["implementation"]==dependencies and cached["runner_sha256"]==filehash(HERE/"arc.py")
            by=cached["arms"]
            continue
        jobs=[(k,"native" if k=="native" else "metal") for k in ("native","grouped_bf16","rotated2","rotated_dual","shared32_single","wide3_cr","new_int8")]
        for name,_,logits,_,_ in layer_major(net,"olmoe",jobs,batch.ids,batch.mask,dev):
            scores=[]
            for j,x in enumerate(chunk):
                # The archived prompt ends immediately before the answer letter.
                z=logits[j,len(x["ids"])-1,x["choices"]].double()
                scores.append(dict(id=x["id"],gold=x["label"],choice=int(z.argmax()),choice_nll=float(z.logsumexp(0)-z[x["label"]])))
            by[name]=scores
        save(dest/f"batch{b//8:02}.json",dict(manifest=filehash(src),runner_sha256=filehash(HERE/"arc.py"),implementation=dependencies,arms=by))
    rows={k:[] for k in by}
    for p in sorted(dest.glob("batch*.json")):
        for k,v in read(p)["arms"].items():rows[k]+=v
    rng=np.random.default_rng(51046);bootstrap=rng.integers(0,32,(16000,32));out={}
    for k,v in rows.items():
        ok=np.array([q["choice"]==q["gold"] for q in v]);ref=np.array([q["choice"]==q["gold"] for q in rows["rotated2"]])
        d=ok.astype(float)-ref
        out[k]=dict(questions=len(ok),correct=int(ok.sum()),mean_choice_nll=float(np.mean([q["choice_nll"] for q in v])),
                        delta_accuracy_vs_rotated=float(d.mean()),paired95=np.percentile(d[bootstrap].mean(1),[2.5,97.5]).tolist())
    save(dest/"summary.json",out);dev.close()
if __name__=="__main__":
    lock=Path.home()/"Library/Caches/rectification-phase5/arc-run.lock"
    lock.parent.mkdir(parents=True,exist_ok=True)
    with lock.open("a") as handle:
        fcntl.flock(handle,fcntl.LOCK_EX)
        main()

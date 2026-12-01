"""Optional independent 16-article validation shard with atomic publication into the canonical run."""
import argparse
import os
from base import HERE,OUT,CACHE,read,filehash
from live5 import setup_docs,fromspec,spec,granite_run
from granite_native import load

def main(index):
    assert 0<=index<3
    plan=read(OUT/"granite/validation/plan.json");manifest=read(HERE/"freeze.json")
    docs,path=setup_docs("granite","validation")
    assert read(path)["algorithm_freeze"]==filehash(HERE/"freeze.json")
    assert filehash(path)==plan["inputs_sha256"]
    assert [d["id"] for d in docs]==plan["article_ids"]
    assert plan["arms"]==manifest["arms"]["granite"]
    for name,digest in (manifest["source_sha256"]|manifest["calibration_sha256"]).items():
        assert filehash(HERE/name)==digest
    from fit import weightpath
    for name,hashes in read(OUT/"granite_fit.json")["weights"].items():
        for l,dig in enumerate(hashes):assert filehash(weightpath("granite",name,l))==dig
    arms=list(map(fromspec,plan["arms"]));batch=f"batch{index:02}"
    canonical=OUT/"granite/validation"/batch
    stage=CACHE/"validation"/filehash(HERE/"freeze.json")/batch
    canonical.mkdir(exist_ok=True,parents=True);model=load()
    sub=docs[index*16:index*16+16]
    granite_run(model,sub,arms,stage)
    for a in arms:
        source=stage/(a.key+".json");target=canonical/source.name
        try:os.link(source,target)
        except FileExistsError:
            left,right=read(source),read(target)
            assert left["input_sha256"]==right["input_sha256"] and left["arm"]==right["arm"]
            for l,r in zip(left["items"],right["items"]):
                assert all(l[k]==r[k] for k in ("id","cluster","nll_sum","correct","logit_sse","max_logit","route_changed","missing_experts","tokens","n_logits","route_total","layer_changed"))
    print(f"Published {len(arms)} frozen arms for {batch}",flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("batch",type=int);main(p.parse_args().batch)

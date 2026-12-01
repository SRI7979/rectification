"""Independent accounting and article-identity checks on all published validation records."""
from analyze import get,costs,label
from base import HERE,OUT,CACHE,ROOT,read,filehash,save
from live5 import fromspec
from wire4 import parts4
def main(only=None):
    f=HERE/"freeze.json";freeze=read(f);docs=read(ROOT/"phase5/inputs/validation.json")
    assert docs["algorithm_freeze"]==filehash(f);expected=[d["id"] for d in docs["items"]]
    result={}
    for model,d,L in (("olmoe",2048,16),("granite",1024,24)):
        if only and only!=model:continue
        stats={}
        for spec in freeze["arms"][model]:
            a=fromspec(spec);records,runs=get(model,"validation",a)
            assert [r["id"] for r in records]==expected and len(records)==48
            for r in records:
                assert r["tokens"]>0 and 0<=r["correct"]<=r["tokens"]
                assert len(r["layer_changed"])==L and r["layer_changed"][0]==0
                assert sum(r["layer_changed"])==r["route_changed"]<=r["missing_experts"]<=8*r["route_changed"]
                assert r["route_total"]==(r["tokens"]+1)*L
                cost=costs(r)
                if a.method=="native":
                    assert r["logit_sse"]==r["max_logit"]==r["route_changed"]==0
                    continue
                n=cost["remote"];p,m,h=parts4(a,d)
                assert n*(p+m+h)==cost["encoded_bytes"] and (p*n,m*n,h*n)==(cost["payload"],cost["scales"],cost["header"])
                assert r["n_logits"]>0 and cost["base_dispatch"]>=n*(16+2*d)
                if a.prediction:
                    assert cost["endpoint_max"]==0 and n==cost["predicted"]+cost["bypassed"]
                    assert cost["half"]<=cost["predicted"]
                stores=int(a.method=="single")+2*int(a.method=="echo")
                assert cost["state_traffic"]==2*stores*n*(d+2*(d//64))
            perpos=(int(a.method=="single")+2*int(a.method=="echo"))*7*(d+2*(d//64))
            assert all(x["persistent_state_bytes"]==perpos*x["padded_positions"] for x in runs)
            hashes=[filehash(OUT/model/"validation"/f"batch{i:02}"/(a.key+".json")) for i in range(3)]
            if model=="granite":
                for i in [1,2]:
                    staged=CACHE/"validation"/filehash(f)/f"batch{i:02}"/(a.key+".json")
                    if not staged.exists():continue
                    earlier=read(staged)
                    for left,right in zip(earlier["items"],runs[i]["items"]):
                        assert all(left[k]==right[k] for k in set(left)-{"cost"})
                        assert all(left["cost"][k]==right["cost"][k] for k in left["cost"] if not k.endswith("_s"))
            stats[label(a)]=dict(articles=len(records),targets=sum(r["tokens"] for r in records),state_bytes_per_padded_position=perpos,
                            return_bytes=sum(costs(r).get("encoded_bytes",0) for r in records),batch_sha256=hashes)
        result[model]=stats
    save(OUT/(f"{only}_audit.json" if only else "final_audit.json"),dict(freeze_sha256=filehash(f),inputs_sha256=filehash(ROOT/"phase5/inputs/validation.json"),models=result))
if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser();p.add_argument("--model",choices=["olmoe","granite"]);main(p.parse_args().model)

"""Compare compatible development forwards to sealed historical article-level metrics."""
from base import OUT,P4,read,save,filehash
from live5 import arm
from study4 import fitted,rotated,dual,native
def main():
    results={}
    for model in ("olmoe","granite"):
        rows={}
        old=P4/"results/dev"
        if model=="olmoe":
            sources=[(a,old/(a.key+".json")) for a in (native,fitted,rotated,dual(rotated))]
            for a in [arm("shared32"),arm("shared32","on",True)]:
                sources.append((a,P4/"results/dev_extra"/(a.key[:-3]+".json")))
        else:
            old=P4/"granite_results/posthoc_dev"
            sources=[(a,old/(n+".json")) for a,n in [(native,"native"),(fitted,"plain"),(arm("mean"),"mean"),(arm("shared32"),"shared")]]
        for a,p in sources:
            new=OUT/model/"dev"/"batch00"/(a.key+".json")
            x=read(p)["items"];y=read(new)["items"]
            assert [r["id"] for r in x]==[r["id"] for r in y]
            fields=["correct","tokens","logit_sse","max_logit","route_total","missing_experts","layer_changed","nll_sum"]
            assert all(r[k]==s[k] for k in fields for r,s in zip(x,y)),(model,a.key)
            rows[a.key]=dict(articles=len(x),tokens=sum(r["tokens"] for r in x),exact_fields=fields,old_file=p.name,old_sha256=filehash(p),new_sha256=filehash(new))
        results[model]=rows
    save(OUT/"replication.json",results)
if __name__=="__main__":main()

"""Development-only descriptive report. Requires completed live candidate batches for both models."""
from collections import Counter
from pathlib import Path

from policies import MODELS, OUT, ROOT, read, write


def batch_rows(paths,stage,model):
    stats={}
    all_ids=[]
    for path in paths:
        obj=read(path);ident=obj["identity"]
        assert ident["model"]==model and ident["stage"]==stage
        all_ids+=ident["ids"]
        for name,items in obj["arms"].items():
            assert [r["id"] for r in items]==ident["ids"]
            stats.setdefault(name,[]).extend(items)
    expected=[d["id"] for d in read(ROOT/"phase8/codec/dev/articles.json")["items"]]
    assert all_ids==expected
    return stats


def cost(rows,mask,width):
    # phase8/codec/live.py counts exactly three transmitted bytes per active expert slot.
    # One sender and one owner each compute xV, zU and one zC_e per selected expert.
    all_m=selected_m=all_e=selected_e=0
    for row in rows:
        per=row["layers"]
        for i,s in enumerate(mask):
            m=int(per["messages"][i]);disp=s["dispatch"]
            payload={"fp8":width+2*(width//128),"nv4":width//2+width//16+4,
                "int4":width//2+2*(width//32),"mx4":width//2+width//32}[disp]
            extra=int(per["dispatch_bytes"][i])-m*(16+payload)
            assert extra%3==0 and 0<=extra//3<=m*8
            slots=extra//3
            all_m+=m;all_e+=slots
            if s["pred"]:
                selected_m+=m;selected_e+=slots
    mac=lambda m,e:2*(2*32*width*m+32**2*e)
    return dict(actual_active_groups=all_m,actual_active_slots=all_e,shared_groups=selected_m,shared_slots=selected_e,
                dense_shared_macs_at_own_routes=mac(all_m,all_e),actual_shared_macs=mac(selected_m,selected_e),
                shared_matrix_macs_removed=1-mac(selected_m,selected_e)/mac(all_m,all_e),
                layer_fraction_removed=1-sum(bool(s["pred"]) for s in mask)/len(mask))


def score(rows):
    den=sum(x["tokens"] for x in rows)
    return dict(articles=len(rows),targets=den,nll=sum(x["nll_sum"] for x in rows)/den,
        accuracy=sum(x["correct"] for x in rows)/den,
        dispatch_bytes=sum(x["dispatch_bytes"] for x in rows),return_bytes=sum(x["return_bytes"] for x in rows))


def results(model):
    design=read(OUT/f"{model}_development_design.json")
    nll=lambda name:design["development_baselines"][name]["nll"]
    work=ROOT/"phase8/codec/results"
    paths=sorted((work/"candidates"/model).glob("batch*.json"))
    arms=batch_rows(paths,"dev",model)
    specs=read(OUT/f"{model}_methods.json")
    sums={k:score(v) for k,v in arms.items() if k!="bf16_grouped"}
    activation=read(OUT/f"{model}_development_design.json")["threshold_pass_ranked_masks"]
    ent=design["entropy"]
    full=nll("fp8_pred4");plain=nll("fp8_ordinary4")
    for name in ("S1","S2"):
        sums[name]["compute"]=cost(arms[name],specs[name],1024 if model=="granite" else 2048)
    for name,v in sums.items():
        both=v["dispatch_bytes"]+v["return_bytes"]
        v["bytes_vs_primary"]=both/design["development_baselines"][design["primary"]]["bytes"]
    sums["S2"]["same_geometry_nll_gain_retained"]=(plain-sums["S2"]["nll"])/(plain-full) if plain>full else None
    r1=OUT/f"{model}_R1.json";conditional=read(r1)
    summary=dict(primary=design["primary"],activation=activation,all_shared_nll=full,ordinary_nll=plain,
                 entropy=ent,live=sums,route_only_alias=design["candidate"]["R1"].get("alias"),
                 route_only_unique="R1" in conditional)
    return summary


if __name__=="__main__":
    for model in MODELS:
        write(OUT/f"{model}_development_summary.json",results(model))

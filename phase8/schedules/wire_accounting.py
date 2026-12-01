"""Independently reconcile entropy table installation and physical per-article payload totals."""
from policies import MODELS, OUT, ROOT, read, write


def account(model):
    result={"batches":[]}
    totals={"wire":0,"tables":0,"dispatch":0}
    paths=sorted((ROOT/"phase8/codec/results/candidates"/model).glob("batch*.json"))
    assert len(paths)==3
    for path in paths:
        data=read(path);assert data["identity"]["stage"]=="dev" and data["identity"]["model"]==model
        rows=data["arms"]["E2"];n=len(rows);table=sum(36 for src in range(8) for dst in range(8) if src!=dst)
        full=0;wire=0;dispatch=0
        for l in range(MODELS[model]):
            shares=[r["layers"]["return_table_bytes"][l] for r in rows]
            assert sum(shares)==table and max(shares)-min(shares)<=1
            for i,r in enumerate(rows):
                stats=r["layers"];groups=stats["messages"][l];physical=stats["return_bytes"][l]-shares[i]
                assert physical%4==0 and physical>=groups*24
                wire+=physical;dispatch+=stats["dispatch_bytes"][l];full+=stats["return_bytes"][l]
        assert full==sum(r["return_bytes"] for r in rows)
        assert dispatch==sum(r["dispatch_bytes"] for r in rows)
        totals["tables"]+=full-wire;totals["wire"]+=wire;totals["dispatch"]+=dispatch
        result["batches"].append(dict(articles=n,tables=int(full-wire),framed_return_bytes=int(wire),
                                      dispatch_bytes=int(dispatch)))
    assert totals["tables"]==len(paths)*MODELS[model]*56*36
    d=read(OUT/f"{model}_development_design.json")
    ref=d["development_baselines"]["fp8_pred4"]["bytes"]
    charged=sum(totals.values())
    result.update(totals={k:int(v) for k,v in totals.items()},fixed64_reference_bytes=ref,total_bytes=int(charged),
                  fraction_saved_vs_fixed64=1-charged/ref,
                  fraction_saved_vs_fixed64_preinstalled_ideal=1-(charged-totals["tables"])/ref)
    return result


if __name__=="__main__":
    write(OUT/"live_entropy_accounting.json",{m:account(m) for m in MODELS})

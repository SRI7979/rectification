"""Matched small-development effects, including resident, terminal and compaction accounting."""
from dataclasses import replace
import math
import numpy as np
from attribution import HERE
from environment4 import read,save,RESULT
from study4 import native,grouped,fitted,rotated,cr,dual,single,path

def summarize():
    ordinary=fitted;unlimited=cr(fitted)
    methods={"native":native,"grouped":grouped,"ordinary":fitted,"unlimited":unlimited,
             "cap1":replace(unlimited,cap=1),"cap2":replace(unlimited,cap=2),"cap4":replace(unlimited,cap=4),
             "mean":replace(fitted,mean=True),"skew":replace(fitted,mean=2),
             "mean_cr":replace(unlimited,mean=True),"skew_cr":replace(unlimited,mean=2),
             "single_30":single(fitted,.3),"single_70":single(fitted,.7),"dual":dual(fitted),
             "rotated":rotated,"rotated_cr":cr(rotated),"rotated_dual":dual(rotated)}
    data={k:read(path("dev",arm)) for k,arm in methods.items()}
    items=read(RESULT/"dev.json")["items"];order=[r["id"] for r in items]
    assert len(items)==len({r["cluster"] for r in items})
    def item_losses(v):
        assert [r["id"] for r in v["items"]]==order
        return np.array([r["nll_sum"]/r["tokens"] for r in v["items"]])
    draws=np.random.default_rng(41004).integers(len(items),size=(16000,len(items)))
    losses={k:item_losses(v) for k,v in data.items()}
    summary={}
    for k,d in data.items():
        rows=d["items"];sizes=[r["tokens"] for r in rows];assert len(set(sizes))==1
        nll=losses[k].mean()
        row=dict(documents=len(rows),targets=sum(sizes),nll=float(nll),ppl=math.exp(nll),
                 accuracy=sum(r["correct"] for r in rows)/sum(sizes),
                 logit_rmse=math.sqrt(sum(r["logit_sse"] for r in rows)/sum(r["n_logits"] for r in rows)),
                 route_set_changed=sum(r["route_changed"] for r in rows)/sum(r["route_total"] for r in rows),
                 persistent_bytes=d["persistent_state_bytes"],bytes_per_position=d["persistent_state_bytes"]/d["padded_positions"],
                 persistent_at_2048_mib=d["persistent_state_bytes"]/d["padded_positions"]*2048/(2**20),
                 store_update_s=d["store_update_seconds"])
        delta={}
        for control in ("ordinary","unlimited","dual","rotated"):
            x=losses[k]-losses[control]
            delta[control]=dict(mean=float(x.mean()),paired_95=np.quantile(x[draws].mean(1),[.025,.975]).tolist(),
                                articles_improving=int((x<0).sum()))
        row["paired_nll"]=delta
        if "layers" in rows[0]:
            layer={a:np.array([r["layers"][a] for r in rows]) for a in rows[0]["layers"]}
            for name in ("remote","encoded_bytes","corrected_sends","eligible_sse","correction_sse","expired_rows","expired_sse",
                         "written_sse","state_traffic","repack_lower_bytes","source_sse","direct_sse"):
                row[name]=float(layer[name].sum())
            row["frequency"]=row["corrected_sends"]/row["remote"]
            row["avg_packet_bytes"]=row["encoded_bytes"]/row["remote"]
            row["peak_metadata"]=int(layer["bookkeeping_bytes"].sum(0).max())
            row["compaction_tensor_peak"]=int(layer["packing_scratch_peak_bytes"].max())
            row["terminal_sse"]=float(layer["outstanding_sse"][:,-1].sum())
            if methods[k].method in ("rect","echo","single"):
                assert np.isclose(row["written_sse"]-row["eligible_sse"]-row["expired_sse"],row["terminal_sse"],rtol=1e-6)
        summary[k]=row
    return dict(split="development; unadjusted resampling intervals; each article has equal scored length",
                stages=["dev","dev_extra"],bootstrap_seed=41004,bootstrap_replicates=len(draws),arms=summary)

if __name__=="__main__":save(HERE/"attribution_results/live_dev.json",summarize())

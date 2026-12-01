"""Keep development quality and local engineering costs distinct from held-out validation."""
from analysis import *
from tables import fmt,emit
def main():
    rows=[]
    for model in ("olmoe","granite"):
        q=load(HERE/f"algorithms/results/{model}_dev_summary.json")["metrics"]
        for p in sorted((R/"variants").glob(model+"-*.json")):
            s=load(p);label=s["variant"]+("_energy" if s["gating"] else "_on");rec=q.get(label)
            if rec is None:continue
            rows.append(dict(model=model,arm=label,messages=s["messages"],development_articles=rec["documents"],dev_nll=rec["nll"],dev_ppl=rec["perplexity"],
                predictor_MiB_per_rank=s["weight_bytes_per_endpoint_layer"]*(16 if model=="olmoe" else 24)/2**20,
                path_gpu_p50_us=med(s),path_gpu_p95_us=p95(s),predictor_relative_RMSE=s["relative_rmse"],bypassed=s["bypassed"],resident_B=s["resident_buffer_bytes"]))
    table(R/"development_quality_cost.csv",rows)
    docs=["# Predictor simplification on development",
        "[F] Loss and perplexity use complete CPU reference forwards on the 12 development articles per model. Timings include both endpoint predictions, encode and combine on the M4. The transposed-input implementation uses BF16 or inline q8 weights. These development numbers informed the frozen choice. Fresh article scores appear separately.",
        emit(["Model","Stateless predictor","Dev NLL","PPL","Installed MiB/rank","96 returns, median µs","p95 µs"],[
            [model_label(r["model"]),r["arm"],fmt(r["dev_nll"],4),fmt(r["dev_ppl"]),fmt(r["predictor_MiB_per_rank"],3),
             fmt(r["path_gpu_p50_us"],1),fmt(r["path_gpu_p95_us"],1)] for r in rows if r["messages"]==96]),
        "[E] Shorter ranks reduce predictor work. Inline q8 storage saves parameter capacity but pays for reconstruction in both endpoints. A host or device BF16 expansion cache would use additional memory. Timings for the alternative tiled FP32 predictor and the original dense-weight path remain available at all tested sizes. [All variant sizes](development_quality_cost.csv) · [Tiled device data](tiled) · [Frozen CPU development selection](../algorithms/freeze.json)"]
    (R/"PREDICTOR_COST.md").write_text("\n\n".join(docs)+"\n")
if __name__=="__main__":main()

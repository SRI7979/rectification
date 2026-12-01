"""Render model and cost tables from archived per-arm estimates and paired intervals."""
import csv
import math
from environment4 import RESULT,read
from wire4 import Arm4
def rows(name):
    with (RESULT/name).open() as f:return list(csv.DictReader(f))
def name(a):
    if a.method=="native":return "Native BF16"
    if a.method=="grouped":return "Grouped BF16"
    codec={"offset":"Fitted","minmax":"Min/max","lloyd":"Rotated","sym":"Signed rotated"}[a.codec]
    codec+=f" {a.bits}b"
    if a.param=="e5m2":codec+=" E5M2"
    if a.codec=="lloyd":codec+=" "+a.fit.upper()
    mode={"plain":"ordinary","rect":"CR","echo":"dual EMA","single":"single EMA"}[a.method]
    if a.prediction:
        mode={"mean":"expert mean","shared32":"shared rank 32"}[a.prediction]+(" stateless" if a.method=="plain" else " + "+mode)
    if a.method!="plain":mode+=f" ({a.storage}, g={a.gain:g}"+(f", β={a.beta:g}" if a.beta else "")+")"
    if a.cap:mode+=f", cap {a.cap}"
    if a.mean:mode+=f", lookup {128 if a.mean==1 else 512} B"
    return f"{codec} · {mode}"
def iv(lo,hi,d=4):return f"[{float(lo):.{d}f}, {float(hi):.{d}f}]"
def main():
    summary=rows("summary.csv");paired=rows("paired.csv");intervals=rows("intervals.csv");lock=read(RESULT/"freeze.json")
    roles={k:Arm4(**v) for k,v in lock["roles"].items()}
    article=next(r for r in summary if r["split"]=="confirm");arc=next(r for r in summary if r["split"]=="arc")
    txt=["# Frozen evaluation tables","",f"[F] WikiText uses {article['clusters']} distinct articles ({int(article['targets']):,} predicted tokens). ARC-Challenge uses {arc['clusters']} separate questions. Multiple roles can share all parameters and one physical run. The tables derive from the raw per-item score and byte records. [Role definitions](freeze.json) · [All endpoints](summary.csv) · [Absolute intervals](intervals.csv) · [Paired intervals](paired.csv)","","## WikiText confirmation","","[E] Smaller NLL, logit RMSE and changed-route fractions favor closer fidelity. Higher next-token accuracy is better. All token scores are teacher-forced.","",
         "| Configuration | NLL | PPL | Next-token accuracy | Logit RMSE | Changed top-8 sets | Returned KiB/target |","|---|---:|---:|---:|---:|---:|---:|"]
    for r in (r for r in summary if r["split"]=="confirm"):
        tag=r["roles"].split("|");n=name(roles[tag[0]])
        if "primary" in tag:n="**"+n+"**"
        cost="—" if not r.get("return_bytes_per_target") else f'{float(r["return_bytes_per_target"])/1024:.2f}'
        txt.append(f'| {n} | {float(r["nll"]):.5f} | {float(r["ppl"]):.3f} | {float(r["accuracy"]):.2%} | {float(r["logit_rmse"]):.4f} | {float(r["routing_change"]):.2%} | {cost} |')
    txt+=["","## Principal family","","[E] Differences are frozen primary minus comparator in nat/target. The intervals resample entire articles in pairs. Negative differences favor the primary.","",
          "| Comparator | Configuration | Difference | Paired 95% | Family-adjusted 98.333% |","|---|---|---:|---|---|"]
    for r in (v for v in paired if v["primary"]=="1"):
        txt.append(f'| {r["rhs"]} | {name(roles[r["rhs"]])} | {float(r["delta"]):+.5f} | {iv(r["lo95"],r["hi95"])} | {iv(r["family_lo"],r["family_hi"])} |')
    txt+=["","## Cost on the same articles","","[E] CPU seconds cover the intervened model, including the host-side instrumented codec. The timing includes page residency and chunk-order effects. Persistent capacity is separate from transient workspace. Dispatch assumes one token record per active remote sender with the exact sender-local expert IDs and BF16 gates.","",
          "| Configuration | Packet B | Return / dispatch MiB | Return saving vs grouped BF16 | Both-leg saving | State B/padded position | Replicated predictor MiB/rank | Active M4 s |","|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in (r for r in summary if r["split"]=="confirm" and r["method"]!="native"):
        txt.append(f'| {name(roles[r["roles"].split("|")[0]])} | {r["packet_bytes"]} | {int(r["return_bytes"])/2**20:.2f} / {int(r["dispatch_bytes"])/2**20:.2f} | {float(r["return_saving_vs_grouped"]):.2%} | {float(r["dispatch_plus_return_saving_vs_grouped"]):.2%} | {float(r["state_bytes_per_padded_position"]):,.0f} | {int(r["predictor_bytes_per_rank"])/2**20:.1f} | {float(r["active_forward_seconds"]):.1f} |')
    txt+=["","## ARC-Challenge","","[E] Question accuracy and restricted-choice NLL use the final answer-letter logits. These are descriptive secondary intervals. WikiText model selection used no ARC outcomes.","",
          "| Configuration | Correct / questions | Accuracy | Item bootstrap 95% | Restricted-choice NLL |","|---|---:|---:|---|---:|"]
    for r in (r for r in summary if r["split"]=="arc"):
        ci=next(i for i in intervals if i["split"]=="arc" and i["key"]==r["key"] and i["metric"]=="choice_accuracy")
        acc=float(r["choice_accuracy"]);num=int(r["clusters"])
        txt.append(f'| {name(roles[r["roles"].split("|")[0]])} | {round(num*acc)}/{num} | {acc:.2%} | {iv(ci["lo95"],ci["hi95"],3)} | {float(r["choice_nll"]):.4f} |')
    txt+=["","[E] Detailed endpoint costs, packet fields, logical state traffic, temporary workspace, per-layer router changes and per-item loss are available in the machine-readable files. [Full summary](summary.csv) · [Article batches](confirm/) · [Question batches](arc/)"]
    (RESULT/"TABLES.md").write_text("\n".join(txt)+"\n")
if __name__=="__main__":main()

"""Render the fixed paired analysis into reviewer-readable result tables."""
import argparse
import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
P8=HERE.parent
MODELS=("olmoe","granite")
DISPLAY={"olmoe":"OLMoE","granite":"Granite"}
LABELS={"bf16_grouped":"Grouped BF16","fp8_fp8":"Joint FP8","nv4_nv4":"Joint NVFP4-style",
        "mx4_mx4":"Joint MXFP4-style","int4_int4":"Joint INT4","fp8_ordinary4":"FP8 + ordinary fitted 4",
        "fp8_pred4":"FP8 + shared32 fitted 4","fp8_pred_cr4":"FP8 + shared32 fitted 4 with feedback",
        "matched_ordinary":"Matched ordinary","A1":"A1 · adaptive ordinary return","R1":"R1 · selective route mean"}
GROUPS={"wiki512":"WikiText · 512 input positions","wiki2048":"WikiText · 2,048 input positions",
        "python":"Python source · shared excerpts"}


def read_json(p):return json.loads(Path(p).read_text())


def summary(stage):
    """The aggregate can exist only after infer.py has verified both complete panels."""
    p=P8/"results"/(stage+".json");info=read_json(p);reg=P8/"design"/(stage+"-lock.json")
    if info["stage"]!=stage or info["release_sha256"]!=hashlib.sha256(reg.read_bytes()).hexdigest():
        raise ValueError("Result and frozen release mismatch")
    if set(info["models"])!=set(MODELS):raise ValueError("Both architectures must be complete")
    registered=read_json(P8/"design/preregistration.json")
    roles=read_json(reg)["roles"]
    for m in MODELS:
        v=info["models"][m]
        panels={"confirm":v} if stage=="confirm" else v
        expected={"confirm":registered["confirmation_n"][m]} if stage=="confirm" else {"wiki512":4,"wiki2048":2,"python":12}
        if panels.keys()!=expected.keys():raise ValueError("Missing study panel")
        for group,study in panels.items():
            if study["roles"]!=roles[m] or study["articles"]!=expected[group]:raise ValueError("Incomplete frozen panel")
            if not set(roles[m].values())<=set(study["arms"]):raise ValueError("Missing comparator")
            if any(a["articles"]!=expected[group] for a in study["arms"].values()):raise ValueError("Missing articles")
    return info


def ci(r,places,scale=1.,sign=False):
    lo,hi=r["ci95"];v=r["estimate"]
    fmt=("+" if sign else "")+f",.{places}f"
    return f"{format(v*scale,fmt)} [{format(lo*scale,fmt)}, {format(hi*scale,fmt)}]"


def arm_name(key,roles):
    name=LABELS.get(key,key)
    if key==roles["finalist"]==roles["ordinary"]:return name+" (finalist = matched ordinary)"
    if key==roles["finalist"]:return name+" (finalist)"
    if key==roles["primary"]:return name+" (primary)"
    return name


def header(cols):
    return ["| "+" | ".join(cols)+" |","|"+"|".join(["---",*(["---:"]*(len(cols)-1))])+"|"]


def table_row(cells):return "| "+" | ".join(str(x) for x in cells)+" |"


def arms(study):
    roles=study["roles"];data=study["arms"]
    order=list(dict.fromkeys([roles[k] for k in ("reference","primary","ordinary","finalist")]+list(data)))
    rows=[]
    for title,fields in [
        (["Policy","NLL (nat/target)","Perplexity","Next-token accuracy (%)","Logit RMSE","Changed routes (%)"],
         [("nll",5,1),("ppl",3,1),("accuracy",2,100),("logit_rmse",4,1),("routing_change",2,100)]),
        (["Policy","Dispatch KiB/target","Return KiB/target","Total KiB/target","Changed top-1 logits (%)","Messages/target"],
         [("dispatch_per_target",2,1/1024),("return_per_target",2,1/1024),("bytes_per_target",2,1/1024),
          ("top1_change",2,100),("messages_per_target",3,1)])]:
        rows+=header(title)
        for key in order:
            v=data[key]["metrics"]
            rows.append(table_row([arm_name(key,roles),*[ci(v[k],prec,scale) for k,prec,scale in fields]]))
        rows+=[""]
    rows+=header(["Policy","Targets","Dispatch bytes","Return bytes","Total bytes","Peak feedback ledger bytes/batch"])
    for key in order:
        arm=data[key]
        rows.append(table_row([arm_name(key,roles),*[f"{arm[k]:,}" for k in ("targets","dispatch_bytes","return_bytes","total_bytes","max_ledger_bytes_per_batch")]]))
    return rows


def paired(study):
    rows=header(["Finalist comparator","Δ NLL (nat/target)","Δ accuracy (pp)","Δ logit RMSE",
                 "Δ changed routes (pp)","Total-byte reduction (%)"])
    for role in ("primary","ordinary"):
        v=study["paired"][role]
        vals=[ci(v[k],prec,scale,True) for k,prec,scale in
              [("nll",5,1),("accuracy",2,100),("logit_rmse",4,1),("routing_change",2,100),("fraction_bytes_saved",2,100)]]
        rows.append(table_row([LABELS.get(study["roles"][role],study["roles"][role]),*vals]))
    return rows


def tests(study):
    rows=header(["Comparator / endpoint","Estimate","Upper t","Upper bootstrap","Threshold","Passed"])
    for comp in ("primary","ordinary"):
        for endpoint in ("nll","cost"):
            v=study["endpoints"][comp+"_"+endpoint]
            fmt=lambda x:f"{x:+,.6f}" if endpoint=="nll" else f"{x:+,.2f}"
            threshold=("strictly below " if endpoint=="nll" else "at most ")+fmt(v["threshold"])
            rows.append(table_row([comp+" / "+("NLL" if endpoint=="nll" else "adjusted bytes/target"),fmt(v["estimate"]),
                fmt(v["upper_t"]),fmt(v["upper_article_bootstrap"]),threshold,"yes" if v["passed"] else "no"]))
    return rows


def render(info):
    confirm=info["stage"]=="confirm"
    lines=["# "+("Fresh confirmation" if confirm else "Descriptive robustness")+" · detailed results","",
           "[F] Brackets give nominal 95% intervals from paired whole-article bootstrap resampling. Accuracy and route-change differences use percentage points. Both-leg bytes include unscored final input positions and use scored next-token targets as the denominator. KiB denotes 1,024 bytes. Logit RMSE and changed unordered top-eight expert sets use grouped BF16 as the reference.",""]
    if confirm:
        lines+=["[F] Formal one-sided tests use α = 0.00625. Each endpoint must satisfy the registered limit under both upper-bound estimators. The cost statistic is finalist minus 0.90 times primary bytes per target, or finalist minus 1.005 times matched-ordinary bytes per target. The NLL test uses finalist minus comparator. The paired descriptive intervals use a different confidence level.",""]
    else:
        lines+=["[D] Each model has four WikiText articles at 512 positions, two at 2,048 positions and twelve shared Python excerpts originally cut at 128 OLMoE positions. Granite retokenizes those excerpts. Bootstrap intervals on two or four independent articles have little resolution and provide no reliable noninferiority assessment. Python results measure teacher-forced source likelihood.",""]
    for m in MODELS:
        panels={"confirm":info["models"][m]} if confirm else info["models"][m]
        for g,study in panels.items():
            title=DISPLAY[m] if confirm else DISPLAY[m]+" · "+GROUPS[g]
            n=study["articles"];target=next(iter(study["arms"].values()))["targets"]
            unit="source files" if g=="python" else "articles"
            lines+=["## "+title,"",f"[D] {n:,} independent {unit} contributed {target:,} scored next-token targets.",""]
            lines+=arms(study)+["","### Paired differences",""]+paired(study)+[""]
            if confirm:lines+=["### Registered endpoints",""]+tests(study)+[""]
    return "\n".join(lines)+"\n"


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("stage",choices=("confirm","robust"));args=p.parse_args()
    path=HERE/(args.stage.upper()+"_TABLES.md");path.write_text(render(summary(args.stage)));print(path)

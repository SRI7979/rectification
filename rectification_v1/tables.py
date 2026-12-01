"""Generate compact, human-readable held-out tables from the machine-readable results."""
from pathlib import Path
import csv
import sys


def main(root):
    with (root/"summary.csv").open() as f:rows=list(csv.DictReader(f))
    with (root/"paired.csv").open() as f:pairs=list(csv.DictReader(f))
    out=["# Frozen evaluation tables","",
         "Realized return traffic includes the packed codes, all numeric parameters and a 16-byte message header. KiB/target divides all remote return bytes by shifted language-model targets. For ARC, passage metrics describe the prompt. The task columns score the answer choice.",""]
    for split,title in [("wiki","WikiText-2"),("lambada","LAMBADA"),("arc","ARC-Easy")]:
        seen=[r for r in rows if r["split"]==split]
        if not seen:continue
        out.extend([f"## {title}","",f'{seen[0]["items"]} examples, {seen[0]["clusters"]} resampling clusters, {seen[0]["scored_tokens"]} passage targets.',"",
                    "| Arm and roles | PPL | Next-token accuracy | Logit RMSE | Changed sets | Return KiB/target | Peak ledger MiB | Task accuracy |",
                    "|---|---:|---:|---:|---:|---:|---:|---:|"])
        for r in sorted(seen,key=lambda x:(-int(x["bits"]),x["method"])):
            label=r["roles"].replace("_"," ") or r["method"]
            wire=f'{float(r["bytes_per_target"])/1024:.2f}' if r["bytes_per_target"] else "—"
            task=f'{float(r["task_accuracy"]):.1%}' if r.get("task_accuracy") else "—"
            out.append(f'| {label} | {float(r["perplexity"]):.3f} | {float(r["next_token_accuracy"]):.2%} | {float(r["logit_rmse"]):.3f} | {float(r["route_set_changed"]):.2%} | {wire} | {int(r["peak_persistent_state_bytes"])/2**20:.2f} | {task} |')
        out+=["","The following differences subtract the comparator from optimized Causal Rectification. Brackets contain the paired 95% cluster-bootstrap interval.","",
              "| Bits | Comparator | ΔNLL [interval] | Δ next-token accuracy, pp [interval] | Δ task accuracy, pp [interval] |",
              "|---:|---|---:|---:|---:|"]
        def ci(p,k,mul=1):
            return f'{float(p["delta_"+k])*mul:+.4f} [{float(p[k+"_lo"])*mul:+.4f}, {float(p[k+"_hi"])*mul:+.4f}]'
        for p in pairs:
            if p["split"]==split and p["left"]=="rect":
                task=ci(p,"task_accuracy",100) if p.get("delta_task_accuracy") else "—"
                out.append(f'| {p["bits"]} | {p["right"].replace("_"," ")} | {ci(p,"nll")} | {ci(p,"accuracy",100)} | {task} |')
        out+=[""]
    out+=["[All aggregate metrics](summary.csv) · [Paired differences and intervals](paired.csv) · [Layer-level diagnostics](mechanism.csv)"]
    (root/"TABLES.md").write_text("\n".join(out)+"\n")


if __name__=="__main__":main(Path(sys.argv[1]))

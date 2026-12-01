"""Join stage-one development scores with measured, representative two-leg Metal latency."""
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
B = HERE/"results/baselines"
M = HERE.parent/"metal/results/baseline"


def read(path):
    return json.loads(path.read_text())


def main():
    lines = ["# Mandatory development baselines", "",
             "[E] Each row summarizes the same 12 historical development articles within its model. "
             "NLL is the sum of next-token losses divided by the target count. "
             "Application bytes include both physical record lengths at every valid position. "
             "Metal latency is the median device-command-buffer time for both codec legs on layer 5 "
             "with 1,024 remote pairs. The latency fixture measures single-M4 codec work. "
             "The end-to-end quality scorer uses CPU BF16 model execution.", ""]
    for model in ("olmoe","granite"):
        merged={}
        for j in range(3):
            d=read(B/model/f"batch{j:05d}.json")
            assert d["controls_compared_exactly"]==4
            for name,rs in d["arms"].items():
                merged.setdefault(name,[]).extend(rs)
        t=read(M/model/"layer05-n1024.json")
        lines += [f"## {model}", "",
                  "| Method | NLL | PPL | Accuracy | Dispatch B/target | Return B/target | Total B/target | Metal µs |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for k,rs in merged.items():
            n=sum(x["tokens"] for x in rs)
            assert len(set(x["id"] for x in rs))==12
            nll=sum(x["nll_sum"] for x in rs)/n
            accuracy=sum(x["correct"] for x in rs)/n
            db=sum(x["dispatch_bytes"] for x in rs)/n
            rb=sum(x["return_bytes"] for x in rs)/n
            lines.append(f"| {k} | {nll:.6f} | {math.exp(nll):.3f} | {accuracy:.3%} | {db:,.0f} | {rb:,.0f} | {db+rb:,.0f} | {t['p50'][k][0]:,.1f} |")
        lines.extend(["",f"[E] Target tokens: {n}. The prospective development margin is "
                      f"{math.log(1.005):.6f} nat/target. The three joint four-bit arms exceed that margin, "
                      "so joint FP8 proceeds as the primary comparator.", ""])
    lines.extend(["[F] Every development batch passed the historical absolute loss, accuracy and packet-byte "
                  "checks and the corresponding grouped-reference routing check. "
                  "The route and logit reference is the physically grouped BF16 arm. "
                  "Full article-level statistics include unordered route-set changes and squared logit errors. "
                  "[Raw scores](results/baselines) · [Metal records](../metal/results/baseline) · [Wire audit](checks/wires.json)", ""])
    content="\n".join(lines)
    p=HERE/"BASELINES.md"
    if p.exists():
        assert p.read_text()==content
    else:
        p.write_text(content)


if __name__=="__main__":
    main()

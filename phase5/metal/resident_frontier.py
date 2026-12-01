"""Render synchronized, per-prompt Granite inference measurements from the resident MPS run."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

from resident_report import ENGINE, HERE, quantile, validate


# The instrumented no-codec control has the same prefill logits as native and is tabulated in RESIDENT.md.
METHODS = {
    "native": ("Native BF16", "o", "#202c3f", 8),
    "grouped_bf16": ("Grouped BF16", "s", "#336aa3", -16),
    "rotated2": ("Rotated ordinary 2-bit", "^", "#a34830", 8),
    "shared32_single": ("Shared32 + single EMA", "D", "#197562", 8),
}


def render(data, output):
    prompt_tokens, generated, warmups, reps = validate(data)
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 5.3), dpi=180)
    fig.subplots_adjust(left=.083, right=.98, bottom=.245, top=.715, wspace=.27)
    fig.text(.083, .91, "Quality and request time on one Apple M4", fontsize=19, fontweight="bold")
    fig.text(.083, .854,
             f"Pretrained Granite  ·  {prompt_tokens} input tokens  ·  {generated} greedy output tokens  ·  CPU-staged expert returns",
             fontsize=11, color="#3a495a")

    for number, (ax, doc) in enumerate(zip(axes, data["documents"]), 1):
        ax.set_title(f"Prompt {number}   ·   {doc['document']}", fontsize=10.4, loc="left", pad=12)
        for arm, (name, marker, color, offset) in METHODS.items():
            total = [trial["total_ms"] for trial in doc["timing"][arm]["samples"]]
            p05, p50, p95 = [quantile(total, q) for q in (.05, .50, .95)]
            nll = doc["numerical"][f"{arm}/{ENGINE[arm]}"]["nll"]
            ax.errorbar(p50, nll, xerr=[[p50-p05], [p95-p50]], fmt=marker,
                        color=color, markersize=7, lw=1.4, capsize=3)
            rate = 1000 * generated / p50
            ax.annotate(f"{name}  ·  {rate:.1f}", (p50, nll), xytext=(0, offset),
                        textcoords="offset points", ha="center", fontsize=8.5,
                        color=color, fontweight="medium")
        ax.set_xlim(205, 600)
        ax.margins(y=.30)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 2.5, 5, 10]))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.set_xlabel("Median full-request latency (ms)", fontsize=10, labelpad=8)
        ax.set_ylabel("Prompt NLL (nats/token)", fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["bottom", "left"]].set_color("#88939c")
        ax.tick_params(axis="both", labelsize=9, color="#88939c")
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dbe1e5", lw=.6)
    fig.text(.083, .109,
             f"Labels give generated tokens/s. Whiskers span observed p05–p95 request times across {reps} repeats after {warmups} warmups.",
             fontsize=9.3, color="#243445")
    fig.text(.083, .06,
             "Two reused development prompts, shown on separate NLL scales. Each point describes one prompt. No network was used.",
             fontsize=9.3, color="#3a495a")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=HERE / "resident-granite-run.json")
    parser.add_argument("--output", type=Path, default=HERE.parent / "results/resident_frontier.png")
    args = parser.parse_args()
    render(json.loads(args.input.read_text()), args.output)

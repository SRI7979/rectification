"""Summarize window-paired quality changes after a complete sweep."""
import argparse
import csv
from pathlib import Path

import numpy as np


def plot_intervals(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    fig, axes = plt.subplots(1, 4, figsize=(11.6, 3.6), sharey=True)
    for ax, bits in zip(axes, (8, 4, 3, 2)):
        selected = [r for r in rows if r["bits"] == bits]
        for y, row in enumerate(selected):
            lo, hi = row["window_bootstrap_lo"], row["window_bootstrap_hi"]
            ax.hlines(y, lo, hi, color="#15746e", lw=2)
            ax.plot(row["ledger_minus_plain_nll"], y, "o", color="#09544f", ms=6)
        ax.axvline(0, color="#787878", lw=1, ls="--", zorder=0)
        ax.set_title(f"{bits} bits", loc="left", fontsize=12)
        ax.xaxis.set_major_locator(MaxNLocator(4))
        ax.tick_params(length=0, pad=6, labelsize=9)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#a0a0a0")
        ax.margins(x=.12)
    axes[0].set_yticks(range(3), ["8 GPUs", "16 GPUs", "32 GPUs"])
    axes[0].set_ylim(2.6, -.6)
    fig.subplots_adjust(left=.085, right=.98, bottom=.26, top=.72, wspace=.22)
    fig.text(.085, .91, "Change in next-token loss with ErrorLedger", fontsize=16, weight="bold")
    fig.text(.085, .82, "Dots show paired means. Bars show 95% window-bootstrap intervals. Each panel has its own scale.", fontsize=10)
    fig.text(.085, .065, "Ledger minus ordinary quantization, nats per token. Values below zero favor ErrorLedger.", fontsize=10)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def compare(root):
    with (root/"windows.csv").open() as f:
        windows = list(csv.DictReader(f))
    table = {(r["mode"], int(r["ranks"]), int(r["bits"]), int(r["window"])): r for r in windows}
    count = len({k[-1] for k in table})
    # The same window resamples for all comparisons. Exploratory intervals.
    samples = np.random.default_rng(1729).integers(count, size=(10000, count))
    rows = []
    for ranks in (8, 16, 32):
        for bits in (8, 4, 3, 2):
            paired = [[table[mode,ranks,bits,i] for i in range(count)] for mode in ("plain","ledger")]
            plain, ledger = [np.array([float(r["nll"]) for r in mode]) for mode in paired]
            delta = ledger - plain
            lo, hi = np.quantile(delta[samples].mean(axis=1), [.025, .975])
            rows.append(dict(ranks=ranks, bits=bits, windows=count,
                             plain_ppl=np.exp(plain.mean()), ledger_ppl=np.exp(ledger.mean()),
                             ledger_minus_plain_nll=delta.mean(), window_bootstrap_lo=lo,
                             window_bootstrap_hi=hi, lower_ledger_nll_windows=int((delta < 0).sum())))
    with (root/"paired.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    plot_intervals(rows, root/"paired_nll.png")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    compare(p.parse_args().output)

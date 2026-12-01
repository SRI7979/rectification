"""Readable tables from frozen item-level results; deduplicate identical arms."""
from pathlib import Path
import csv
from common import OUT,read

def csvrows(name):
    with (OUT/name).open() as f:return list(csv.DictReader(f))
ORDER=("native","grouped","v1_plain","v1_cr","v1_echo","2_strongest","2_rotation","2_matched","2_proposed","2_cr",
       "2_cr_matched","2_compact_echo","2_full_echo","3_strongest","3_rotation","3_matched","3_proposed","3_cr","3_cr_matched","3_compact_echo")
TITLES={"native":"Native BF16","grouped":"Grouped BF16","v1_plain":"Frozen ordinary","v1_cr":"Frozen v1 CR","v1_echo":"Frozen Echo"}
def label(x):
    if x in TITLES:return TITLES[x]
    n,v=x.split("_",1)
    return n+"b "+{"strongest":"budget ordinary","rotation":"rotated ordinary","matched":"matched ordinary",
        "proposed":"proposal","cr":"temporal","cr_matched":"temporal codec, ordinary",
        "compact_echo":"compact Echo","full_echo":"FP32 Echo"}[v]
def main():
    summary=csvrows("summary.csv");pairs=csvrows("paired.csv");txt=["# Confirmation measurements",""]
    for split in ("lambada","wiki"):
        txt.extend([f"## {split.title()}","",
                    "| Role(s) | PPL | NLL | Next-token % | Logit RMSE | Changed route % | KiB/target | State KiB/position |",
                    "|---|---:|---:|---:|---:|---:|---:|---:|"])
        table=[r for r in summary if r["split"]==split]
        for r in sorted(table,key=lambda r:min(ORDER.index(k) for k in r["roles"].split("|"))):
            names=" / ".join(label(k) for k in ORDER if k in r["roles"].split("|"))
            wire=f'{float(r["wire_kib_target"]):.2f}' if r["roles"]!="native" else "—"
            txt.append(f'| {names} | {float(r["ppl"]):.3f} | {float(r["nll"]):.5f} | {100*float(r["accuracy"]):.2f} | {float(r["logit_rmse"]):.4f} | {100*float(r["route_change"]):.2f} | {wire} | {float(r["state_bytes_per_padded_token"])/1024:.2f} |')
        txt.extend(["","| Paired NLL comparison | Difference | 95% interval | Adjusted primary interval |",
                    "|---|---:|---:|---:|"])
        for r in pairs:
            if r["split"]!=split or r["metric"]!="nll":continue
            adj=f'[{float(r["family_lo"]):+.5f}, {float(r["family_hi"]):+.5f}]' if r["primary"]=="1" else "—"
            txt.append(f'| {label(r["lhs"])} minus {label(r["rhs"])} | {float(r["delta"]):+.5f} | [{float(r["lo95"]):+.5f}, {float(r["hi95"]):+.5f}] | {adj} |')
        txt+=[""]
    txt+=["Identical configurations share a row. Wire and state values apply to the expert-return leg and allocated residual state. The FP64 scorer evaluates all vocabulary entries at scored positions. Routing changes count unordered top-eight sets at each real position and layer. The primary family uses 98.333% intervals. [Absolute intervals](intervals.csv) · [All paired endpoints](paired.csv) · [Byte and timing components](summary.csv)",""]
    (OUT/"TABLES.md").write_text("\n".join(txt))
if __name__=="__main__":main()

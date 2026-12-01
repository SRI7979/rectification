"""Independently recheck the planned article splits, frozen source bindings, and look chain."""
import argparse
import hashlib
from pathlib import Path
import numpy as np

from common import CACHE,HERE,ROOT,SHARDS,locked,read,sha


def grams(tokens):
    # Full values retained through a hashable fixed-length byte string; no text comparisons by ID alone.
    a=np.asarray(tokens,dtype="<u4")
    return {a[i:i+32].tobytes() for i in range(len(a)-31)}


def main():
    ap=argparse.ArgumentParser();ap.add_argument("--record",action="store_true");args=ap.parse_args()
    f=read(HERE/"freeze.json")
    for p,h in (f["design"]|f["wp1_scorer"]).items():assert sha(ROOT/p)==h
    assert sha(ROOT/"phase6/sha256.json")==f["seal_phase6"]
    assert sha(HERE/"power.json")==f["power_sha256"]
    pwr=read(HERE/"power.json");assert all(sha(ROOT/p)==h for p,h in pwr["phase6_sources"].items())
    files=["panel.json","panel_deepseek.json","panel_wp4.json"]
    digests=[f["panel_sha256"],f["replication_panel_sha256"],f["wp4_panel_sha256"]]
    panels=[read(HERE/q) for q in files]
    spanmap=set();titles=set();ids=set();audit={}
    assert all(x["meta"]==panels[0]["meta"] for x in panels)
    for p,h in panels[0]["meta"]["prior_inputs"].items():
        path=ROOT/p
        assert sha(path)==h
        archived=np.load(path,allow_pickle=False) if path.suffix==".npy" else [r["ids"] for r in read(path)["items"] if "ids" in r]
        for seq in archived:spanmap.update(grams(seq))
    assert len(spanmap)==panels[0]["meta"]["prior_token_spans"]
    for i,h in enumerate(SHARDS):
        assert sha(CACHE/"rectification-phase7"/f"train-{i:05}-of-00002.parquet")==h
    for name,p,h in zip(files,panels,digests):
        assert sha(HERE/name)==h
        for item in p["items"]:
            assert item["cluster"] not in titles and item["id"] not in ids
            assert len(item["ids"])==64 and len(item["granite_ids"])>=2
            codes=grams(item["ids"])
            assert codes.isdisjoint(spanmap),item["id"]
            titles.add(item["cluster"]);ids.add(item["id"]);spanmap.update(codes)
        audit[name]=dict(articles=len(p["items"]),sha256=h)
    assert all(a["articles"]==max(f["looks"]) for a in audit.values())
    result=dict(passed=True,freeze_sha256=sha(HERE/"freeze.json"),panels=audit,distinct_articles=len(titles),
                total_distinct_checked_spans=len(spanmap),zero_shared_contiguous_32_token_spans=True,
                planning_inputs=len(pwr["phase6_sources"]),files_bound=len(f["design"])+len(f["wp1_scorer"]))
    if args.record:locked(HERE/"audit.json",result)
    print(result)

if __name__=="__main__":main()

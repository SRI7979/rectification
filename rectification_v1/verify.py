"""Validate study coverage, input isolation, packet accounting and frozen evidence."""
from pathlib import Path
import csv
import json
from collections import defaultdict
from itertools import combinations
import sys

from audit import verify_files,ROOT
from data import filehash
from method import Arm,width_bytes
from runner import source_hash


def load(p):return json.loads(p.read_text())


def verify(root):
    assert verify_files()==50
    lock=load(root/"freeze.json")
    assert lock["protocol_sources"]==source_hash()
    for f,h in lock["files"].items():assert filehash(root/f)==h
    assert load(root/"completed.json")["freeze_sha256"]==filehash(root/"freeze.json")
    orig=load(ROOT/"olmoe/results/manifest.json")["window_starts"]
    wiki=load(root/"wiki_inputs.json")["items"];dev=load(root/"dev_inputs.json")
    assert dev["source_sha256"]!=load(root/"wiki_inputs.json")["source_sha256"]
    for item in wiki:
        s=int(item["id"]);assert all(s+128<=o or o+128<=s for o in orig)
    for x,y in combinations(wiki,2):assert abs(int(x["id"])-int(y["id"]))>=128
    cases={}
    for split in ("dev","wiki","lambada","arc"):
        docs=load(root/(split+"_inputs.json"))["items"]
        expected={i["id"]:i for i in docs}
        assert len(expected)==len(docs)
        groups=defaultdict(set)
        paths=(root/split).glob("*.json" if split=="dev" else "batch*/*.json")
        for p in paths:
            d=load(p);a=Arm(**d["arm"])
            assert a.key==p.stem
            for x in d["items"]:
                id_=x["id"];assert id_ not in groups[a.key];groups[a.key].add(id_)
                n=len(expected[id_]["ids"]);assert n-1==x["tokens"]
                assert x["n_logits"]==(n-1)*50304 and x["route_total"]==n*16
                assert 0<=x["correct"]<=n-1 and x["layer_changed"][0]==0
                assert x["route_changed"]==sum(x["layer_changed"])
                if a.method=="native":assert x["logit_sse"]==0 and x["route_changed"]==0
                else:
                    l=x["layers"]
                    for i,(sends,visits) in enumerate(zip(l["remote"],l["revisits"])):
                        assert 0<=visits<=sends
                        if i==0:assert visits==0
                        if a.method=="rect" and i==0:assert l["correction_sse"][i]==0
                        b=a.bits if i<a.depth else 0
                        payload,scales,header=width_bytes(b,a.group,a.codec,a.scale_bytes)
                        assert l["payload"][i]==payload*sends and l["scales"][i]==scales*sends and l["header"][i]==header*sends
        assert all(ids==set(expected) for ids in groups.values())
        if split!="dev":
            for b in (("4","2") if split=="wiki" else ("4",)):
                roles=lock["selection"][b]["roles"]
                names=roles if split=="wiki" else ["rect","matched_plain","best_plain","echo","echo_plain"]
                assert all(Arm(**roles[n]).key in groups for n in names)
        cases[split]=[len(groups),len(docs),len({x["cluster"] for x in docs}),sum(len(x["ids"])-1 for x in docs)]
    with (root/"summary.csv").open() as f:
        summary={(r["split"],r["key"]):r for r in csv.DictReader(f)}
    with (root/"paired.csv").open() as f:
        for r in csv.DictReader(f):
            assert float(r["nll_lo"])<=float(r["nll_hi"])
            if r["left"]=="rect" and r["right"]=="matched_plain":
                roles=lock["selection"][r["bits"]]["roles"]
                a,z=[summary[r["split"],Arm(**roles[n]).key] for n in ("rect","matched_plain")]
                assert abs(float(r["delta_bytes_per_target"])-(float(a["bytes_per_target"])-float(z["bytes_per_target"])))<1e-8
    print(json.dumps(cases,indent=2))

if __name__=="__main__":verify(Path(sys.argv[1]))

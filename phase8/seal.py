"""Seal the completed local record, or verify every sealed Phase 8 and predecessor artifact."""
import argparse
import sys
from pathlib import Path
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H/"design"))
from io8 import sha,lock,read,historical
def terminal():
    assert sha(H/"release/rectification-v15.bundle")==read(H/"results/release_check.json")["bundle_sha256"]
    for name in ("confirm","robust"):
        p=H/"design"/(name+"-lock.json");d=read(p)
        assert read(H/"results"/(name+".json"))["release_sha256"]==sha(p)
        for registry in (d["instruments"],*d["scorer_per_model"].values()):
            for k,v in registry.items():assert sha(H.parent/k)==v
    for m,n in (("olmoe",1536),("granite",2048)):
        full=read(H/"results/confirm.json")["models"][m];assert full["articles"]==n and len(full["endpoints"])==4
        assert read(H/"results/audit_stats.json")["confirm"][m]["articles"]==n
        metal=read(H/"metal/results/final"/m/"aggregate-n1024.json")
        assert isinstance(metal["passed"],bool)
        assert len(metal["counts"])==(16 if m=="olmoe" else 24)
    for f in ("REPORT.md","paper/Every_Bit_Counts.md","paper/AI_USE.md","paper/AUDIT_GUIDE.md","paper/NOVELTY.md",
              "REPRODUCE.md","release/rectification-v15.bundle","results/release_check.json"):
        assert (H/f).is_file(),f
def main():
    ap=argparse.ArgumentParser();ap.add_argument("action",choices=["create","check"]);a=ap.parse_args()
    terminal();ancestor=historical()
    files={str(p.relative_to(H)):sha(p) for p in sorted(H.rglob("*")) if p.is_file() and p!=H/"sha256.json"}
    if any("__pycache__" in s or s.endswith(".tmp") for s in files):raise ValueError("Temporary files in research tree")
    value=dict(files=len(files),sha256=files,historical=ancestor,stage="final V1.5",closed=True)
    if a.action=="create":lock(H/"sha256.json",value)
    else:assert value==read(H/"sha256.json")
    print(f"Verified {len(files)} Phase 8 files and {ancestor['verified_files']} historical files. Seal {sha(H/'sha256.json')}")
if __name__=="__main__":main()

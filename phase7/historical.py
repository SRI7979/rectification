"""Verify every predecessor's recorded bytes and exact tree membership after adding phase7/."""
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
HERE=ROOT/"phase7"
PHASE6="17ee9b429208e353cc4be7e8fc47c38a5955e2b43e3773c712944b41e1f357da"


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def records(p):return json.loads(p.read_text())


def verify():
    sixth=ROOT/"phase6/sha256.json"
    assert sha(sixth)==PHASE6
    p6=records(sixth)
    fifth=ROOT/"phase5/sha256.json"
    assert sha(fifth)==p6["historical_phase5_manifest"]
    p5=records(fifth)
    prior=ROOT/"phase5/results/prior.json"
    assert sha(prior)==p5["sha256"]["results/prior.json"]
    pre=records(prior)
    table=pre|{"phase5/"+k:v for k,v in p5["sha256"].items()}|{"phase5/sha256.json":sha(fifth)}
    assert len(table)==len(pre)+p5["files"]+1
    old_count=len(table)
    table|={"phase6/"+k:v for k,v in p6["sha256"].items()}|{"phase6/sha256.json":PHASE6}
    names={str(f.relative_to(ROOT)) for d in ROOT.iterdir() if d!=HERE
           for f in ([d] if d.is_file() else d.rglob("*")) if f.is_file()}
    if table.keys()!=names:raise ValueError(f"Historical membership mismatch: {names^table.keys()}")
    for path,expected in table.items():
        if sha(ROOT/path)!=expected:raise ValueError(f"Historical digest mismatch: {path}")
    return dict(phase6_manifest=PHASE6,phase6_files=p6["files"],historical_before_phase6=old_count,
                verified_including_phase6_manifest=len(table))


if __name__=="__main__":print(json.dumps(verify(),indent=2))

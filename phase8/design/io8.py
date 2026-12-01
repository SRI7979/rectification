"""Phase 8 read-only historical verification and immutable records."""
import hashlib
import json
import os
from pathlib import Path
import tempfile

ROOT=Path(__file__).resolve().parents[2]
HOME8=ROOT/"phase8"
P7="d4b3137c99c152a9125a42b01ec3d90831cac3acb1da797bbf3d08294ef4df3b"
def read(p):return json.loads(Path(p).read_text())
def sha(p):
    with Path(p).open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def canonical(x):return hashlib.sha256(json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()
def lock(p,value):
    p=Path(p)
    p.parent.mkdir(parents=True,exist_ok=True)
    if p.exists():
        if read(p)!=value:raise ValueError(f"Existing record differs: {p}")
        return
    with tempfile.NamedTemporaryFile("w",dir=p.parent,delete=False) as f:
        json.dump(value,f,ensure_ascii=False,separators=(",",":"),allow_nan=False);f.write("\n")
        tmp=Path(f.name)
    try:
        os.link(tmp,p)
    except FileExistsError:
        if read(p)!=value:raise
    finally:tmp.unlink()

def historical():
    assert sha(ROOT/"phase7/sha256.json")==P7
    p7=read(ROOT/"phase7/sha256.json")
    s6=p7["historical"]["phase6_manifest"]
    assert sha(ROOT/"phase6/sha256.json")==s6
    p6=read(ROOT/"phase6/sha256.json");s5=p6["historical_phase5_manifest"]
    assert sha(ROOT/"phase5/sha256.json")==s5
    p5=read(ROOT/"phase5/sha256.json")
    assert sha(ROOT/"phase5/results/prior.json")==p5["sha256"]["results/prior.json"]
    files=read(ROOT/"phase5/results/prior.json")
    for name,manifest,digest in (("phase5",p5,s5),("phase6",p6,s6),("phase7",p7,P7)):
        files.update({name+"/"+k:v for k,v in manifest["sha256"].items()});files[name+"/sha256.json"]=digest
    actual={str(p.relative_to(ROOT)) for d in ROOT.iterdir() if d!=HOME8 for p in ([d] if d.is_file() else d.rglob("*")) if p.is_file()}
    assert files.keys()==actual,actual^files.keys()
    assert all(sha(ROOT/k)==v for k,v in files.items())
    return dict(verified_files=len(files),phase7_manifest=P7,phase7_files=p7["files"])

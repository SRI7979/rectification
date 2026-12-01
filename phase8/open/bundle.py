"""Produce a deterministic research source distribution without model weights or machine files."""
import argparse
from pathlib import Path
import hashlib
import json
import zipfile
H=Path(__file__).resolve().parents[1];R=H.parent
def digest(b):return hashlib.sha256(b).hexdigest()
def build(dest):
    excluded={"__pycache__",".git",".DS_Store","release"}
    files={}
    def add(p,key=None):
        if p.is_file() and not set(p.relative_to(R).parts)&excluded:
            files[key or p.relative_to(R).as_posix()]=p
    for p in H.rglob("*"):add(p) if p.name not in {"sha256.json","release_check.json"} else None
    # Frozen reference operator and its historical Python import tree. No historical model outcomes are recomputed.
    for dirname in ("olmoe","rectification_v1","phase3","phase4","phase6/sideinfo","phase7/frontier"):
        for p in (R/dirname).glob("*.py"):add(p)
    for dirname in ("phase4/prediction_results/models","phase4/granite_results/models"):
        for factors in ("mean","shared32"):
            for p in (R/dirname/factors).glob("*.safetensors"):add(p)
    for p in (R/"phase6/sideinfo/weights").glob("*.safetensors"):add(p)
    for name in ("phase7/environment.json","phase7/REPORT.md","phase7/deepseek/REPORT.md","phase7/cuda/REPORT.md",
                 "phase7/mechanism/THEORY.md","phase7/references/sources.json","phase7/references/verify.py","phase6/quality/checkpoints.py",
                 "olmoe/results/manifest.json","phase4/granite_results/checkpoint.json"):add(R/name)
    for name in ("phase7/design/common.py","phase7/design/sample.py","phase5/algorithms/base.py","phase5/algorithms/fit.py","phase5/metal/codec.metal",
                 "phase6/resident/device.metal","phase6/resident/timer.py","phase6/resident/timer.mm",
                 "phase7/integer/mix_fp.metal","phase7/integer/fixed.py","phase7/integer/fixtures.py",
                 "phase4/results/fit.json","phase4/results/dev.json","phase6/quality/results/checkpoints.json"):
        add(R/name)
    for j in range(3):
        for m in ("olmoe","granite"):
            prefix="" if m=="olmoe" else "granite-"
            add(R/f"phase6/sideinfo/results/{prefix}dev-{j}.json")
            add(R/f"phase7/mechanism/matched/{m}/batch{j:02}.json")
    add(H/"open/LICENSE","LICENSE");add(H/"open/NOTICE.md","NOTICE.md");add(H/"open/requirements.txt","requirements.txt")
    add(H/"REPRODUCE.md","README.md")
    entries={}
    def emit(z,key,data):
        meta=zipfile.ZipInfo(key,date_time=(2026,11,30,0,0,0));meta.create_system=3;meta.external_attr=0o100644<<16
        z.writestr(meta,data,compress_type=zipfile.ZIP_DEFLATED,compresslevel=4)
    dest.parent.mkdir(parents=True,exist_ok=True)
    tmp=dest.with_suffix(".partial")
    with zipfile.ZipFile(tmp,"w") as z:
        for key,p in sorted(files.items()):
            data=p.read_bytes();entries[key]=digest(data);emit(z,key,data)
        emit(z,"DISTRIBUTION.json",json.dumps(entries,sort_keys=True,separators=(",",":")).encode())
    tmp.replace(dest);print(len(entries),"files in",dest)
if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("output",type=Path);build(ap.parse_args().output)

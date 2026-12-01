"""Optionally prepare the two pinned public model caches, one model at a time."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch
import requests
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"olmoe"))
import prepare
from phase8_public_ck import verify_cache
def main():
    ap=argparse.ArgumentParser();ap.add_argument("model",choices=["olmoe","granite"]);ap.add_argument("--cache",type=Path)
    a=ap.parse_args();name=a.model
    registry=json.loads((ROOT/"phase8/design/checkpoints.json").read_text())[name]
    hub="allenai/OLMoE-1B-7B-0125" if name=="olmoe" else "ibm-granite/granite-3.0-1b-a400m-base"
    default="errorledger-olmoe" if name=="olmoe" else "rectification-granite-1b"
    cache=a.cache or Path.home()/"Library/Caches"/default;cache.mkdir(parents=True,exist_ok=True)
    revision=registry["revision"];base=f"https://huggingface.co/{hub}/resolve/{revision}"
    files=registry["verified_files"]
    if any(not (cache/k).exists() for k in files):
        resp=requests.get(f"https://huggingface.co/api/models/{hub}/tree/{revision}",timeout=60);resp.raise_for_status()
        entries={e["path"]:e for e in resp.json()}
        for name_,entry in files.items():
            p=cache/name_
            if p.exists():continue
            if name_.endswith(".safetensors"):
                with patch.object(prepare,"BASE",base):prepare.convert(cache,entries[name_],4)
            else:
                response=requests.get(f"{base}/{name_}",timeout=60);response.raise_for_status()
                if hashlib.sha256(response.content).hexdigest()!=entry["sha256"]:raise ValueError(name_)
                part=p.with_suffix(".part");part.write_bytes(response.content);os.replace(part,p)
    verify_cache(ROOT,name,cache);print(name,revision,"verified")
if __name__=="__main__":main()

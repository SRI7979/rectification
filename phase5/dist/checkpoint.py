"""Verify BF16 checkpoint and tokenizer inputs against archived hashes; reads only."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
def verify(model,path):
    if model=="granite":
        m=json.loads((ROOT/"phase4/granite_results/checkpoint.json").read_text())
        expected={k:v.get("bf16_sha256",v.get("sha256")) for k,v in m["files"].items()}
    else:
        m=json.loads((ROOT/"olmoe/results/manifest.json").read_text())
        expected={k:v for k,v in m["input_file_sha256"].items() if not k.endswith(".parquet")}
    keys=json.loads((path/"model.safetensors.index.json").read_text())["weight_map"]
    assert set(keys.values())<=set(expected)
    for k,h in expected.items():
        with (path/k).open("rb") as f:assert hashlib.file_digest(f,"sha256").hexdigest()==h,k
    print(model,m["revision"],len(expected),"files verified")

if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("--architecture",choices=["olmoe","granite"],required=True)
    a.add_argument("--checkpoint",type=Path,required=True);v=a.parse_args();verify(v.architecture,v.checkpoint)

"""Pin and verify Granite publisher objects, then round every F32 weight to BF16."""
from pathlib import Path
import hashlib
import json
import sys
from unittest.mock import patch
import requests

HERE=Path(__file__).resolve().parent
sys.dont_write_bytecode=True
sys.path.insert(0,str(HERE.parent/"olmoe"))
import prepare

MODEL="ibm-granite/granite-3.0-1b-a400m-base"
REV="d91cbed802d85eb1b32374623331f6ab2b37403a"
BASE=f"https://huggingface.co/{MODEL}/resolve/{REV}"
CACHE=Path.home()/"Library/Caches/rectification-granite-1b"
RESULT=HERE/"granite_results"
def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()
def fetch(url):
    r=requests.get(url,timeout=90)
    r.raise_for_status()
    return r
def main():
    CACHE.mkdir(exist_ok=True,parents=True)
    RESULT.mkdir(exist_ok=True)
    spec=fetch(f"https://huggingface.co/api/models/{MODEL}/tree/{REV}").json()
    manifest=RESULT/"checkpoint.json"
    prev=json.loads(manifest.read_text()) if manifest.exists() else {}
    files={}
    for entry in spec:
        name=entry["path"]
        dest=CACHE/name
        if name.endswith(".json"):
            content=fetch(f"{BASE}/{name}").content
            blob=hashlib.sha1(f"blob {len(content)}\0".encode()+content).hexdigest()
            assert blob==entry["oid"]
            if dest.exists():assert dest.read_bytes()==content
            else:dest.write_bytes(content)
            files[name]={"bytes":len(content),"git_blob":blob,"sha256":sha(dest)}
        if name.endswith(".safetensors"):
            if dest.exists() and name in prev.get("files",{}):
                assert sha(dest)==prev["files"][name]["bf16_sha256"]
            elif dest.exists():
                # A previous completed shard before a later transfer interruption.
                side=dest.with_suffix(".sha256")
                assert side.read_text().strip()==sha(dest)
            else:
                with patch.object(prepare,"BASE",BASE):prepare.convert(CACHE,entry,4)
                dest.with_suffix(".sha256").write_text(sha(dest)+"\n")
            files[name]={"fp32_bytes":entry["size"],"publisher_fp32_sha256":entry["lfs"]["oid"],
                         "bf16_bytes":dest.stat().st_size,"bf16_sha256":sha(dest)}
    data={"publisher":MODEL,"revision":REV,"cast":"nearest-even FP32 to BF16","files":files}
    if prev:assert prev==data
    else:manifest.write_text(json.dumps(data,indent=2,sort_keys=True)+"\n")
if __name__=="__main__":main()

"""Seal the complete research package after independent verification, or check an existing seal."""
import argparse
import json
import sys
sys.dont_write_bytecode=True
from study import HERE,verify_previous,read,filehash
SEAL=HERE/"sha256.json"
def snapshot():
    files=sorted(p for p in HERE.rglob("*") if p.is_file() and p!=SEAL)
    junk=[p for p in files if "__pycache__" in p.parts or p.name in {".DS_Store"} or p.suffix in {".pyc",".dylib",".tmp"}]
    if junk:raise RuntimeError(f"Unintended artifacts: {junk}")
    return {str(p.relative_to(HERE)):filehash(p) for p in files}
def main(action):
    assert verify_previous()==read(HERE/"results/prior.json")
    audit=read(HERE/"results/verification.json")
    if not audit["complete"] or not audit["all_requested_passed"]:raise RuntimeError("Complete the independent verification before sealing")
    hashes=snapshot()
    payload=dict(format=1,previous_file_count=len(read(HERE/"results/prior.json")),files=len(hashes),sha256=hashes)
    if action=="create" and not SEAL.exists():
        with SEAL.open("x") as f:json.dump(payload,f,indent=2);f.write("\n")
    if not SEAL.exists() or read(SEAL)!=payload:raise RuntimeError("Phase 5 file membership or contents differ from seal")
    print(f'{len(hashes)} Phase 5 files verified, manifest SHA-256 {filehash(SEAL)}')
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("action",choices=["create","check"]);main(p.parse_args().action)

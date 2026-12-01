"""Verify the sealed baseline without modifying a prior phase's tree-membership rules."""
import argparse
import hashlib
import json
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
P5=ROOT/'phase5'
DIGEST='767983a86bf785cacd1c1ddc408c63c80e3c0dda42433c13677a54b5884c064e'
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def verify():
    seal=P5/'sha256.json'
    if sha(seal)!=DIGEST:raise ValueError('Unexpected Phase 5 manifest')
    p5=json.loads(seal.read_text())
    prior=json.loads((P5/'results/prior.json').read_text())
    files=prior|{'phase5/'+k:v for k,v in p5['sha256'].items()}|{'phase5/sha256.json':DIGEST}
    all_paths={str(p.relative_to(ROOT)) for p in ROOT.rglob('*') if p.is_file() and not p.is_relative_to(HERE)}
    if files.keys()!=all_paths:raise RuntimeError(f'Historical file membership differs: {all_paths^files.keys()}')
    for k,v in files.items():
        if sha(ROOT/k)!=v:raise ValueError(k)
    return dict(historical_files=len(files),pre_phase5=len(prior),phase5_including_manifest=p5['files']+1,
                phase5_manifest_sha256=DIGEST,ancestor_table_sha256=sha(P5/'results/prior.json'))
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--record',action='store_true');v=a.parse_args();out=verify()
    p=HERE/'results/baseline.json'
    if v.record and not p.exists():p.write_text(json.dumps(out,indent=2)+'\n')
    if json.loads(p.read_text())!=out:raise ValueError('Historical binding mismatch')
    print(out)

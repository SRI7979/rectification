"""Freeze and run an additional fixed 48-article joint-precision comparison, independent of primary selection."""
import argparse
from statistics import NormalDist
from time import perf_counter
from pathlib import Path
import numpy as np
import torch
from live_api import streams,provenance,metric
from layer import ARMS
from shared import ROOT,HERE,OUT,CACHE4,read,filehash,write,runner
from environment4 import seed_model
from dataclasses import asdict

NAMES=('native','bf16_grouped','bf16_shared32_single','fp8_fp8','fp8_shared32_single')
DEST=OUT/'secondary'
SOURCE=ROOT/'phase6/quality/results/olmoe/confirmation_inputs.json'
RATE_FREEZE=ROOT/'phase6/quality/results/freeze.json'

def design():
    archive=read(SOURCE);docs=archive['items'][:48];assert len(docs)==len(set(d['cluster'] for d in docs))==48
    assert all(len(d['ids'])==64 for d in docs) and archive['freeze']==filehash(RATE_FREEZE)
    return dict(protocol=filehash(HERE/'FRESH.md'),manifest=filehash(SOURCE),rate_freeze=filehash(RATE_FREEZE),
        sources=provenance()|{'secondary.py':filehash(HERE/'secondary.py'),'live_api.py':filehash(HERE/'live_api.py')},
        arms=[asdict(a) for a in ARMS if a.name in NAMES],documents=[d['id'] for d in docs],clusters=[d['cluster'] for d in docs],
        prior_seal=filehash(ROOT/'phase5/sha256.json'),n=48,independent_windows=48,batch=8,bootstrap_seed=63148)
def freeze():
    locked=DEST/'freeze.json';d=design()
    if locked.exists():assert read(locked)==d
    else:
        assert not any(DEST.glob('batch*.json'))
        write(locked,d)
def run():
    plan=read(DEST/'freeze.json');assert plan==design()
    digest=filehash(DEST/'freeze.json');docs=read(SOURCE)['items'][:48];net=seed_model(CACHE4);torch.set_num_threads(1)
    arms=[a for a in ARMS if a.name in NAMES]
    for j in range(0,48,8):
        sub=docs[j:j+8];b=runner.Batch(net,sub,DEST);target=DEST/f'batch{j//8}.json'
        if target.exists():
            old=read(target);assert old['input_sha256']==b.tag and old['freeze']==digest and set(old['arms'])==set(NAMES)
            continue
        t=perf_counter();rows={}
        for k,y,st in streams(net,{a.name:(b.ids,b.mask) for a in arms},arms):
            r=torch.stack(st.ids).reshape(16,*b.ids.shape,8)
            if k=='native':ref,rt=y,r
            assert torch.equal(r[0],rt[0]);items=[]
            for i,d in enumerate(sub):
                z=metric(y[i,:63],r[:,i,:64],ref[i,:63],rt[:,i,:64],b.ids[i,1:64]);z.update(id=d['id'],cluster=d['cluster'])
                for f in ('messages','dispatch_bytes','return_bytes','mismatch_sse'):
                    z[f]=sum(l[f][i] for l in st.layers)
                items.append(z)
            rows[k]=items
        write(target,dict(freeze=digest,input_sha256=b.tag,arms=rows,elapsed_s=perf_counter()-t))
        print('completed batch',j//8,flush=True)

@torch.inference_mode()
def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['freeze','run']);o=p.parse_args()
    if o.action=='freeze':freeze()
    else:run()
if __name__=='__main__':main()

"""Fit the preregistered sparse predictor policy solely on old development return groups."""
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys
from unittest.mock import patch

import torch
from safetensors.torch import load_file

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'phase7/frontier'))
import model as frontier
from protocol import dispatch
from wire4 import decode4,encode4


def digest(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def locations(arch,l):
    cache=Path.home()/'Library/Caches';granite=arch=='granite'
    base='rectification-phase5/algorithm-traces/granite/dev' if granite else 'rectification-phase4/pairs/dev/batch00'
    weights='granite_results' if granite else 'prediction_results'
    return cache/base/f'{l:02d}.safetensors',ROOT/'phase4'/weights/'models/shared32'/f'{l:02d}.safetensors'


def compare(arch,l):
    archive,w=locations(arch,l)
    f=load_file(str(archive));nexp=32 if arch=='granite' else 64
    full=f['rows'].long();groups=f['document'].unique(sorted=True)
    assert len(groups)==12 and len(full.unique())==len(full)
    selected=[]
    for key in groups:
        values=torch.where(f['document']==key)[0]
        assert len(values)>=8
        selected.extend(values[(2*j+1)*len(values)//16].item() for j in range(8))
    i=torch.tensor(selected)
    row=full[i];size=int(row.max())+1
    width=f['h'].shape[1]
    hidden=torch.zeros(size,width,dtype=torch.bfloat16);hidden[row]=f['h'][i]
    ids=torch.zeros(size,8,dtype=torch.long);ids[row]=f['experts'][i].long()
    gate=torch.zeros(size,8,dtype=torch.bfloat16);gate[row]=f['gates'][i]
    owner=ids[row]//(nexp//8)
    active,inv=(row[:,None]*8+owner).flatten().unique(sorted=True,return_inverse=True)
    remote=torch.where(active%8!=active//8%8)[0];keys=active[remote]
    vals=(f['raw'][i]*gate[row,:,None]).flatten(0,1).float()
    y=torch.zeros(len(active),width).index_add_(0,inv,vals).bfloat16().float()[remote]
    batches,*_=dispatch(hidden,ids,gate,active,remote,nexp,l,'fp8',None)
    weights=frontier.granite_weights if arch=='granite' else frontier.side.weights
    with patch.object(frontier.side,'weights',weights):
        cfg=frontier.side.Config('calibrate',dispatch='fp8',returns='fitted',predictor='shared32')
        p,h=frontier.side.make_predictions(cfg,batches,hidden,None,keys,l)
    assert torch.equal(p,h)
    result={}
    for bit in (4,3):
        arm=frontier.METHODS[f'fp8_ordinary{bit}'].codec
        sse=[]
        for pred,restore in ((0.,0.),(p,h)):
            codes=encode4(y-pred,arm,keys//8,keys%8,l)
            estimate=decode4(codes,arm,width,l)+restore
            sse.append(float((estimate.double()-y.double()).square().sum(dtype=torch.float64)))
        result[str(bit)]=dict(ordinary_sse=sse[0],predicted_sse=sse[1],enabled=bool(sse[0]>0 and sse[1]<=.90*sse[0]))
    return dict(layer=l,documents=len(groups),original_flattened_rows=row.tolist(),remote_groups=len(keys),rate=result,
                capture_sha256=digest(archive),weight_sha256=digest(w))


@torch.inference_mode()
def main():
    target=HERE/'development_masks.json'
    if target.exists():raise SystemExit('A policy estimate already exists.')
    supplement=json.loads((HERE/'wp4_supplement.json').read_text())
    assert digest(HERE/'WP4_SCHEDULE.md')==supplement['supplement_sha256']
    assert digest(HERE/'freeze.json')==supplement['base_freeze_sha256']
    torch.set_num_threads(1)
    values={}
    for name,total in (('olmoe',16),('granite',24)):
        layers=[compare(name,i) for i in range(total)]
        masks={str(b):[s['rate'][str(b)]['enabled'] for s in layers] for b in (4,3)}
        values[name]=dict(layers=layers,enabled=masks)
        print(name,{b:sum(v) for b,v in masks.items()},flush=True)
    src=[Path(__file__),ROOT/'phase7/frontier/model.py',ROOT/'phase6/sideinfo/layer.py',
         ROOT/'phase6/sideinfo/protocol.py',ROOT/'phase4/prediction_api.py',ROOT/'phase4/wire4.py',
         ROOT/'phase3/codec.py',ROOT/'phase3/offset.py',ROOT/'phase4/granite_fit.py']
    obj=dict(design_sha256=digest(HERE/'wp4_supplement.json'),sources={str(p.relative_to(ROOT)):digest(p) for p in src},
             torch=str(torch.__version__),calibration='archived native expert return targets, shared32 using reconstructed FP8 inputs, zero history',models=values)
    with target.open('x') as f:json.dump(obj,f,indent=2,allow_nan=False);f.write('\n')


if __name__=='__main__':main()

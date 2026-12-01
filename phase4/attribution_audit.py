"""Independent checks on development/selection inputs and live communication accounting."""
from collections import defaultdict
from dataclasses import replace
import struct
import numpy as np
import pyarrow.parquet as pq
import torch
from transformers import AutoTokenizer
from environment4 import CACHE4,RESULT,read,filehash,save,V1
from study4 import fitted,cr,dual,single
from live4 import State4
from attribution import HERE,load_table
from wire4 import encode4

def inputs():
    def partitions(path):
        named={};name=None
        for v in pq.read_table(path,columns=["text"]).column(0).to_pylist():
            v=v.strip()
            if v.count("=")==2 and v.startswith("= ") and v.endswith(" ="):
                name=v;named.setdefault(name,[])
            elif v and name:named[name].append(v)
        return {n:"\n\n".join(v) for n,v in named.items()}
    old=set()
    for source,manifest in [("validation.parquet","dev"),("test.parquet","wiki")]:
        path=CACHE4/source
        assert filehash(path)==read(V1/f"results/{manifest}_inputs.json")["source_sha256"]
        old.update(partitions(path))
    source=CACHE4/"phase4-wiki-train.parquet";all_docs=partitions(source)
    tok=AutoTokenizer.from_pretrained(CACHE4,local_files_only=True)
    used=set();all_ids=set();report={}
    for split in ("fit","dev","select"):
        d=read(RESULT/f"{split}.json")
        assert d["source_sha256"]==filehash(source)
        retok=0
        for item in d["items"]:
            n=item["cluster"];k=item["id"];offs=item["offset"]
            assert n not in old|used and k not in all_ids
            used.add(n);all_ids.add(k)
            text=all_docs[n]
            raw=tok(text,add_special_tokens=False,return_offsets_mapping=True,verbose=False)
            m=len(item["ids"])
            assert item["ids"]==raw["input_ids"][offs:offs+m]
            char=raw["offset_mapping"]
            assert item["text"]==text[char[offs][0]:char[offs+m-1][1]]
            retok+=item["ids"]==tok(item["text"],add_special_tokens=False)["input_ids"]
        report[split]=dict(distinct_articles=len(d["items"]),match_source_token_window=len(d["items"]),
                           text_matches_source_offsets=len(d["items"]),standalone_text_retokenizes_exactly=retok,
                           distinct_scored_lengths=sorted({len(r["ids"])-1 for r in d["items"]}))
    return dict(prior_split_titles=len(old),article_overlap=0,duplicate_ids=0,stages=report)

def q8(v):
    z=v.reshape(-1,64)
    s=(z.abs().max(1).values/127).to(torch.float16).float()
    return (z.div(s.clamp_min(1e-30)[:,None]).round().clamp_(-127,127)*s[:,None]).flatten()

def unpack(p,arm,l):
    c=np.unpackbits(p[16:528],bitorder="little").reshape(-1,2)
    k=torch.from_numpy((c[:,0]+2*c[:,1]).astype(np.int64))
    meta=torch.from_numpy(np.array(struct.unpack("<128e",p[528:].tobytes()),dtype=np.float32))
    delta,anchor=[v.repeat_interleave(32) for v in meta.split(64)]
    decoded=k*delta+anchor
    if arm.mean:
        tb=load_table(skew=arm.mean==2)
        if arm.mean==2:k=k+4*torch.bucketize(anchor/delta.clamp_min(1e-30),torch.tensor([-2.5,-1.5,-.5]))
        decoded=decoded+delta*tb[l,k].float()
    return decoded

@torch.inference_mode()
def live():
    torch.set_num_threads(1)
    arms=[fitted,cr(fitted),*(replace(cr(fitted),cap=c) for c in (1,2,4)),
          replace(cr(fitted),storage="bf16"),single(fitted,.3),dual(fitted),
          replace(fitted,mean=True),replace(fitted,mean=2),replace(cr(fitted),mean=2)]
    mask=torch.tensor([[1,1,1,1],[1,1,0,0]],dtype=torch.bool)
    results=[]
    for arm in arms:
        rng=torch.Generator().manual_seed(31919);state=State4(arm,mask)
        memory={};starts={};bytes_sent=0
        for l in range(8):
            ix=torch.stack([torch.randperm(64,generator=rng)[:8] for _ in range(8)])
            v=torch.randn(8,8,2048,generator=rng).bfloat16()
            state.record(torch.ones_like(ix).bfloat16(),ix)
            out=state.combine(v,ix,64)
            reference=torch.zeros_like(out)
            hit={};active=set();expiration={}
            for t in torch.where(mask.flatten())[0].tolist():
                grouped=defaultdict(list)
                for j,e in enumerate(ix[t].tolist()):grouped[e//8].append(v[t,j])
                decoded_groups=[]
                for s,contributions in sorted(grouped.items()):
                    y=torch.stack(contributions).float().sum(0).bfloat16().float()
                    k=t*8+s
                    if s==t%8:decoded_groups.append(y);continue
                    active.add(k)
                    old=memory.get(k)
                    eligible=old is not None and (not arm.cap or l-starts[k]<=arm.cap)
                    assert eligible or old is None
                    if arm.method=="echo":
                        f,g=old if eligible else (torch.zeros_like(y),torch.zeros_like(y))
                        m=.35*f+.65*g
                    else:m=old if eligible else torch.zeros_like(y)
                    if eligible:hit[k]=m
                    u=y+arm.gain*m
                    packet=encode4(u[None],arm,torch.tensor([t]),torch.tensor([s]),l)
                    tag=struct.unpack("<IHHBBBBHH",packet[0,:16])
                    assert tag[:7]==(t,s,t%8,l,2,5,2) and tag[7]==2048 and tag[8]==0
                    bytes_sent+=len(packet[0])
                    q=unpack(packet[0],arm,l)
                    decoded_groups.append(q)
                    r=u-q
                    if arm.method=="echo":
                        memory[k]=(q8(.7*f+.3*r),q8(.3*g+.7*r))
                    elif arm.method!="plain":
                        r=arm.beta*m+(1-arm.beta)*r
                        memory[k]=q8(r) if arm.storage=="q8" else r.bfloat16().float()
                    starts[k]=l
                reference[t]=torch.stack(decoded_groups).sum(0).bfloat16()
            if arm.cap:
                for k in list(memory):
                    if k not in active and l-starts[k]>=arm.cap:
                        expiration[k]=memory.pop(k)
            layer=state.layers[l]
            assert torch.equal(out,reference)
            assert int(layer["corrected_sends"].sum())==len(hit)
            assert int(layer["expired_rows"].sum())==len(expiration)
            assert int(layer["encoded_bytes"].sum())==len(active)*784
            for k,expected in (("eligible_sse",hit),("expired_sse",expiration),
                               ("outstanding_sse",memory)):
                total=0.
                for value in expected.values():
                    vec=.35*value[0]+.65*value[1] if isinstance(value,tuple) else value
                    total+=vec.double().square().sum().item()
                assert abs(layer[k].sum().item()-total)<max(1e-6,3e-6*total)
        results.append(dict(arm=arm.key,layers=8,checked_remote_packet_bytes=bytes_sent))
    return results

if __name__=="__main__":
    save(HERE/"attribution_results/live_audit.json",dict(input_audit=inputs(),live_audit=live()))

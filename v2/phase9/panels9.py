import sys,json
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H.parents[1]/'phase8/open'))
import allocate as a
def main():
    spans,titles,_=a.exclusions()
    for name in ('confirmation','robust512','robust2048','code'):
        for r in a.read(a.D/(name+'.json'))['items']:
            titles.update([r['cluster']]);spans.update(a.span_digests(r['ids']))
    for n in ('phase4-wiki-train.parquet','validation.parquet','test.parquet'):
        titles.update(a.prior.texts([a.CACHE/'errorledger-olmoe'/n]))
    docs=a.prior.texts(a.prior.corpus(False))
    ot,gt=[Tokenizer.from_file(str(a.CACHE/c/'tokenizer.json')) for c in ('errorledger-olmoe','rectification-granite-1b')]
    pool=sorted(t for t,v in docs.items() if len(v)>=1500 and t not in titles)
    rng=np.random.default_rng(91307);rows=[]
    for idx in rng.permutation(len(pool)):
        t=pool[idx];ids=ot.encode(docs[t],add_special_tokens=False).ids
        if len(ids)<64:continue
        off=int(rng.integers(len(ids)-63));ids=ids[off:off+64];text=ot.decode(ids,skip_special_tokens=False)
        if ot.encode(text,add_special_tokens=False).ids!=ids or text not in docs[t]:continue
        s=a.span_digests(ids)
        if s&spans:continue
        spans.update(s);rows.append(dict(id=f'p9-{idx}-{off}',cluster=t,ids=ids,granite_ids=gt.encode(text,add_special_tokens=False).ids))
        if len(rows)==440:break
    assert len(rows)==440
    for k,items in [('cal',rows[:24]),('fresh',rows[24:])]:a.lock(H/(k+'.json'),items)
if __name__=='__main__':main()

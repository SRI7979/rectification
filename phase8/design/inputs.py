"""Freeze scorer inputs and stage-one prospective design before model selection."""
import sysconfig
import sys
from pathlib import Path
from tokenizers import Tokenizer
from io8 import ROOT,HOME8,lock,read,sha
D=HOME8/"design"
MODELS=("olmoe","granite")
def build():
    full=read(D/"confirmation.json")["items"]
    long=sum((read(D/(k+".json"))["items"] for k in ("robust512","robust2048")),[])
    cache=Path.home()/"Library/Caches"
    token=[Tokenizer.from_file(str(cache/c/"tokenizer.json")) for c in ("errorledger-olmoe","rectification-granite-1b")]
    names="argparse ast calendar contextlib copy csv dataclasses difflib enum fractions functools statistics".split()
    assert sys.version_info[:3]==(3,12,14)
    code=[]; files={}
    for name in names:
        path=Path(sysconfig.get_path("stdlib"))/(name+".py")
        files[path.name]=sha(path)
        # Start inside the implementation, skipping header lines and licensing preambles.
        text=path.read_text(); text=text[text.index("\n",len(text)//2)+1:]
        enc=token[0].encode(text[:4000],add_special_tokens=False)
        for start in range(16):
            ids=enc.ids[start:start+128]
            sample=text[enc.offsets[start][0]:enc.offsets[start+127][1]]
            if token[0].encode(sample,add_special_tokens=False).ids==ids:break
        else:raise ValueError(name)
        gi=token[1].encode(sample,add_special_tokens=False).ids
        code.append(dict(id="cpython31214-"+name,cluster=name+".py",ids=ids,granite_ids=gi,text=sample,domain="CPython"))
    lock(D/"code.json",dict(revision="v3.12.14",repository="https://github.com/python/cpython",sources=files,items=code))
    for model,n in zip(MODELS,(1536,2048)):
        lock(D/"inputs"/(model+"-confirm.json"),dict(items=full[:n]))
    lock(D/"inputs/robust.json",dict(items=long+code))
    paths=[D/"PROTOCOL.md",HOME8/"schedules/PROTOCOL.md",HOME8/"metal/PROTOCOL.md",D/"additional.md",D/"panels.py",D/"inputs.py",D/"confirmation.json",D/"robust512.json",D/"robust2048.json",D/"code.json",*(D/"inputs").glob("*.json")]
    lock(D/"preregistration.json",dict(files={str(p.relative_to(ROOT)):sha(p) for p in sorted(paths)},phase7_manifest=sha(ROOT/"phase7/sha256.json"),confirmation_n=dict(olmoe=1536,granite=2048),fresh_scoring_begun=False))
if __name__=="__main__":build()

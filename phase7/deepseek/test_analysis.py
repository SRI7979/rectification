"""In-memory study design and disposable synthetic articles exercise pass, fail, cross-rate and tamper cases."""
import json
import tempfile
from pathlib import Path
from unittest.mock import patch

import selection


def put(p,obj):
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(obj))


def example(root,rate):
    docs=[dict(id=str(i)) for i in range(12)]
    win="fp8_pred"+str(rate)
    methods=list(dict.fromkeys(["fp8_fp8","fp8_ordinary4","fp8_ordinary"+str(rate),win]))
    plan=dict(arms=methods,winner=win,items=docs,replicates=600,alpha=.00625,margin=.004987541511)
    design,decision,panel=[root/n for n in ["design","decision","panel"]]
    for p in [design,decision,panel]:put(p,{})
    src="phase7/deepseek/selection.py"
    ident=dict(probe=False,source={src:selection.sha(selection.ROOT/src)},arms=methods,
               design=selection.sha(design),decision=selection.sha(decision),panel=selection.sha(panel))
    put(root/"identity.json",ident)
    fid=selection.sha(root/"identity.json")
    weights={}
    for n in range(26):
        f=root/f"layer{n}"
        f.write_text("test calibration")
        weights[f.name]=selection.sha(f)
    put(root/"calibration.json",dict(identity=ident,weights=weights))
    bound=selection.sha(root/"calibration.json")
    for expected,extra in [(True,.001),(False,.08)]:
        checks={}
        for i,item in enumerate(docs):
            n=8+i;values={}
            for k in ["native",*methods]:
                messages=0 if k=="native" else 100;slots=messages+20 if messages else 0
                stride=(2096 if k in ("native","fp8_fp8") else 16+2048*int(k[-1])//8+128)
                loss=1.2+(extra if k==win else .03 if "ordinary" in k else 0.)
                values[k]=dict(n=n,nll_sum=n*loss,correct=0,routes=n*26,route_changed=0,logit_sse=1.,
                               logit_elements=12,dispatch_bytes=2096*messages+5*slots,return_bytes=stride*messages,
                               messages=messages,remote_slots=slots,ledger_allocation=0,max_endpoint_error=0)
            p=root/"articles"/f"{i:05d}.json"
            put(p,dict(id=item["id"],native_exact=True,identity=fid,calibration_sha256=bound,methods=values))
            checks[p.name]=selection.sha(p)
        put(root/"complete.json",dict(identity=fid,n=len(docs),calibration_sha256=bound,methods=methods,article_files=checks))
        with patch.object(selection,"specification",return_value=plan):
            result=selection.analyze(root,design,decision,panel)
            assert len(result["contrasts"])==(6 if rate==3 else 4)
            assert all(c["passed"] for c in result["contrasts"].values())==expected
            p.write_bytes(p.read_bytes()+b' ')
            try:selection.analyze(root,design,decision,panel)
            except AssertionError:pass
            else:raise AssertionError("Tampered record accepted")


if __name__=="__main__":
    with tempfile.TemporaryDirectory() as d:
        for r in (4,3):example(Path(d)/str(r),r)
    print("Synthetic pass/fail fixtures, both rates and digest rejection passed")

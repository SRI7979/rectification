"""Record the two matched-byte predictor promotions before any live predictor results."""
import numpy as np
from environment4 import HERE4,RESULT,read,locked,filehash

def gate():
    root=HERE4/"prediction_results"
    paths=sorted(root.glob("layer??.json"))
    assert len(paths)==16
    layers=[read(p)["methods"] for p in paths]
    def by_doc(name):
        return sum(np.asarray(v[name]["doc_energy_residual_quant_count"]) for v in layers)
    zero=by_doc("zero")[:,2]
    budget={"mean":4*2**20,"shared32":10*2**20}
    facts={}
    for k in budget:
        d=by_doc(k); rel=d[:,2].sum()/zero.sum()
        facts[k]=dict(r2_centered=float(1-d[:,1].sum()/sum(v[k]["centered_energy"] for v in layers)),
                      grouped_coded_sse_ratio=float(rel),articles_improving=int((d[:,2]<zero).sum()))
        assert rel<=.95 and facts[k]["articles_improving"]>len(zero)/2
    locked(RESULT/"predict_gate.json",dict(promoted=list(budget),static_bytes=budget,observed=facts,
           evidence={p.name:filehash(p) for p in paths},fit=filehash(RESULT/"fit.json"),development=filehash(RESULT/"dev.json")))
if __name__=="__main__":gate()

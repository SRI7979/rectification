"""Supplementary paired contrasts of previously frozen, already scored transfer arms."""
import numpy as np
from environment4 import read,save
from granite_prepare import RESULT
from wire4 import Arm4

def main():
    plan=read(RESULT/"transfer_plan.json");roles=plan["roles"];docs=plan["docs"]
    draws=np.random.default_rng(41022).integers(len(docs),size=(16000,len(docs)))
    costs={};data={}
    for k in ("primary","predict_stateless","predict_cr","predict_dual","dual","dual_unpredicted","fitted_echo","ordinary","fitted"):
        key=Arm4(**roles[k]).key
        rows=[v for j in range(4) for v in read(RESULT/"transfer"/f"batch{j:02d}"/(key+".json"))["items"]]
        assert [r["id"] for r in rows]==[d["id"] for d in docs]
        data[k]=np.array([r["nll_sum"] for r in rows]);costs[k]=np.array([r["tokens"] for r in rows])
    pairs=[("primary","predict_dual"),("primary","predict_cr"),("primary","predict_stateless"),("predict_stateless","ordinary"),
           ("predict_stateless","fitted"),("dual","fitted_echo"),("dual","predict_dual"),("primary","dual_unpredicted")]
    result={}
    for a,b in pairs:
        assert np.array_equal(costs[a],costs[b]);n=costs[a]
        delta=data[a]-data[b];bs=delta[draws].sum(1)/n[draws].sum(1)
        result[f"{a} minus {b}"]=dict(nll=float(delta.sum()/n.sum()),paired95=np.quantile(bs,[.025,.975]).tolist())
    save(RESULT/"paired_companions.json",dict(scope="post-hoc paired contrasts among already frozen and evaluated transfer roles",seed=41022,contrasts=result))
    for k,v in result.items():print(k,f"{v['nll']:+.4f}",[round(x,4) for x in v["paired95"]])
if __name__=="__main__":main()

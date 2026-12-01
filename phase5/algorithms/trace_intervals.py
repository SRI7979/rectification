"""Exploratory paired article intervals for the fixed developmental routing traces."""
import numpy as np
from base import OUT,read,save
def main():
    res={}
    for model in ("olmoe","granite"):
        layers=read(OUT/(model+"_screen.json"));out={};idx=np.random.default_rng(51024).integers(12,size=(16000,12))
        for pred in ["mean","shared32"]:
            for baseline in ["on","matched_random","static","oracle"]:
                values={}
                for field in ["doc_relative","doc_sse"]:
                    def agg(policy):return np.array([l[pred]["full"][policy][field] for l in layers]).sum(0)
                    a,b=agg("energy"),agg(baseline);ratio=a[idx].sum(1)/b[idx].sum(1)
                    values[field]=dict(ratio=float(a.sum()/b.sum()),lower=float(np.quantile(ratio,.025)),upper=float(np.quantile(ratio,.975)))
                out[pred+"_energy_over_"+baseline]=values
        res[model]=out
    save(OUT/"trace_intervals.json",res)
if __name__=="__main__":main()

"""Summarize all full-model development arms and rank/placement interventions."""
import csv
import math
from collections import defaultdict
from common import OUT,read
from analysis import write
def main():
    out=[]
    for stage in ("screen","challenge","expanded","ranks","mixed"):
        for p in sorted((OUT/stage).glob("*.json")):
            d=read(p);items=d["items"];n=sum(i["tokens"] for i in items)
            loss=sum(i["nll_sum"] for i in items)/n
            def layer(k):return sum(sum(i.get("layers",{}).get(k,[])) for i in items)
            out.append(dict(stage=stage,key=p.stem,n=n,nll=loss,ppl=math.exp(loss),
                accuracy=sum(i["correct"] for i in items)/n,
                rmse=math.sqrt(sum(i["logit_sse"] for i in items)/sum(i["n_logits"] for i in items)),
                route_changed=sum(i["route_changed"] for i in items)/sum(i["route_total"] for i in items),
                wire_kib_target=layer("encoded_bytes")/1024/n,payload=layer("payload"),params=layer("scales"),
                headers=layer("header"),sends=layer("remote"),visits=layer("revisits"),
                state_kib_per_token=d["persistent_state_bytes"]/d["padded_positions"]/1024,seconds=d["seconds"]))
    write(OUT/"development.csv",out)
if __name__=="__main__":main()

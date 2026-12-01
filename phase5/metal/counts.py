"""Reconstruct the exact expert multiplicities behind the resident GPU fixture sizes."""
from cases import *
from environment4 import save
from safetensors import safe_open
def main():
    result=[]
    for model in ("olmoe","granite"):
        if model=="granite":p=Path.home()/"Library/Caches/rectification-phase5/algorithm-traces/granite/dev/05.safetensors"
        else:p=Path.home()/"Library/Caches/rectification-phase4/pairs/dev/batch00/05.safetensors"
        with safe_open(p,framework="pt") as source:ids=source.get_tensor("experts").long()
        e=64 if model=="olmoe" else 32
        for n in (1,8,32,96,256,1024,4096):
            row=0;groups=0;slots=0;experts=set();owners=set()
            while groups<n:
                chosen=ids[row%len(ids)];ranks=chosen//(e//8)
                for sender in ranks.unique(sorted=True).tolist():
                    if sender==row%8:continue
                    members=chosen[ranks==sender];slots+=len(members);experts.update(members.tolist());owners.add(sender);groups+=1
                    if groups==n:break
                row+=1
            result.append(dict(model=model,messages=n,positions=row,expert_slots=slots,unique_experts=len(experts),active_senders=len(owners)))
    save(HERE.parent/"results/trace_counts.json",result)
if __name__=="__main__":main()

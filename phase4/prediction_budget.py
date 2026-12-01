"""Post-screen, three-layer fixed-trace controls. No candidate can enter selection from this analysis."""
import json
import torch
from prediction_fit import load,params,paths,score,PROBES,pca,physical,H,RESULT,save

# A common representation permits exactly the same grouped score() for all probe models.
# Shared inputs/outputs are expanded only for evaluation. Logical sharing is charged separately.
def factors(train,f,layer):
    x,g,ex,index,mx,my,_,_=f
    ecount=len(index);desired=8;one=2
    z=torch.arange(len(x))
    obs=train["raw"][z,z%8].float()-my[ex[z,z%8]]
    global_v=pca(x,one,8991+layer)
    global_u=pca(obs,one,9071+layer)
    out={}
    def make(name,r):
        out[name]={"kind":"expert","A":torch.zeros(ecount,H,r,dtype=torch.bfloat16),
                   "B":torch.zeros(ecount,r,H,dtype=torch.bfloat16),"b":my.bfloat16().clone()}
    for name,r in (("independent1",1),("shared_input2",2),("shared_output2",2),("placement_cluster8",8)):
        make(name,r)
    # Stable expert placement clusters, one per sender. Fit on routed training slots in each cluster.
    cluster_factors=[]
    for s in range(8):
        i,j=torch.where(ex//8==s)
        take=torch.linspace(0,len(i)-1,min(2048,len(i))).long()
        i,j=i[take],j[take]
        cluster_factors.append((pca(x[i],desired,61901+8*layer+s),
                                pca(train["raw"][i,j].float()-my[ex[i,j]],desired,62901+8*layer+s)))
    def setfit(name,e,A,B):
        W=out[name];A=A.bfloat16().float();B=B.bfloat16().float()
        W["A"][e]=A;W["B"][e]=B;W["b"][e]=(my[e]-(mx[e]@A)@B).bfloat16()
    for e,(i,j) in enumerate(index):
        if len(i)<2:continue
        a=g[i,j];a=a/a.square().mean().sqrt().clamp_min(1e-18)
        X=(x[i]-mx[e])*a[:,None]
        Y=(train["raw"][i,j].float()-my[e])*a[:,None]
        K=X@X.T;rho=.12*K.diag().mean()+1e-5
        L=torch.linalg.cholesky(K+rho*torch.eye(len(K)))
        torch.manual_seed(41701+layer*64+e)
        U=torch.svd_lowrank(Y,q=min(136,len(i)),niter=1)[2][:,:1].bfloat16().float()
        setfit("independent1",e,X.T@torch.cholesky_solve(Y@U,L),U.T)
        setfit("shared_output2",e,X.T@torch.cholesky_solve(Y@global_u,L),global_u.T)
        Z=X@global_v;K=Z.T@Z;rho=.125*K.diag().mean()+1e-5
        B=torch.linalg.solve(K+rho*torch.eye(one),Z.T@Y)
        setfit("shared_input2",e,global_v,B)
        V,U=cluster_factors[e//8];Z=X@V;K=Z.T@Z;rho=.125*K.diag().mean()+1e-5
        C=torch.linalg.solve(K+rho*torch.eye(desired),Z.T@(Y@U)).bfloat16().float()
        # b is derived from the separately rounded C. Evaluate the true factored
        # form (below), so this path does not round an expanded A a second time.
        out["placement_cluster8"].setdefault("C",torch.zeros(64,8,8,dtype=torch.bfloat16))[e]=C
        out["placement_cluster8"]["b"][e]=(my[e]-((mx[e]@V)@C)@U.T).bfloat16()
    return out,cluster_factors

def main():
    torch.set_num_threads(1)
    from unittest.mock import patch
    from prediction import grouped
    result={}
    for layer in PROBES:
        t=load("fit",layer);d=load("dev",layer);pairs=paths(d);f=params(t)
        out,clusters=factors(t,f,layer);x,g,ex,index,mx,my,*_=f
        cond=my.bfloat16();a=g.square()
        denom=torch.zeros(64).index_add_(0,ex.flatten(),a.flatten())
        pool=(my*denom[:,None]).sum(0)/denom.sum()
        out["pooled_mean"]=physical(dict(kind="mean",b=pool.expand(64,-1)))
        out["misassigned_mean"]=physical(dict(kind="mean",b=cond.reshape(8,8,H).roll(1,1).reshape(64,H)))
        original=json.loads((RESULT/f"layer{layer:02d}.json").read_text())
        base=original["methods"]["zero"]["doc_energy_residual_quant_count"]
        def summarize(q):
            tot=torch.tensor(q["doc_energy_residual_quant_count"],dtype=torch.float64).sum(0)
            ref=torch.tensor(base,dtype=torch.float64).sum(0)
            return dict(target_SSE=float(tot[0]),residual_SSE=float(tot[1]),return_SSE=float(tot[2]),
                        baseline_return_SSE=float(ref[2]),centered_SST=q["centered_energy"])
        rows={}
        for name,w in out.items():
            if name!="placement_cluster8":
                rows[name]=summarize(score(d,pairs,w,layer));continue
            def clustered(h,ids,gates,w,rows,sender,ranks=8):
                # For individual expert diagnostics ranks=64, so map sender back to physical cluster.
                cluster=sender if ranks==8 else sender//8
                pred=torch.empty(len(rows),H)
                for k in cluster.unique().tolist():
                    pick=cluster==k;V,U=clusters[k]
                    p=dict(kind="shared",V=V.bfloat16(),U=U.T.bfloat16(),C=w["C"],b=w["b"])
                    pred[pick]=grouped(h,ids,gates,p,rows[pick],sender[pick],ranks)
                return pred
            with patch("prediction_fit.grouped",clustered):rows[name]=summarize(score(d,pairs,w,layer))
        for name in ("mean","shared8","shared32","expert8","expert32"):
            rows[name]=summarize(original["methods"][name])
        result[str(layer)]=rows
        print(layer,{k:round(v["return_SSE"]/v["baseline_return_SSE"],3) for k,v in rows.items()},flush=True)
    byte_counts={"pooled_mean":16*H*2,"misassigned_mean":16*64*H*2,"mean":16*64*H*2,
        "independent1":16*2*(64*H+2*64*H),"shared_input2":16*2*(64*H+2*H+64*2*H),
        "shared_output2":16*2*(64*H+2*H+64*2*H),"placement_cluster8":16*2*(64*H+8*2*8*H+64*8*8),
        "shared8":16*2*(64*H+2*8*H+64*8*8),"shared32":16*2*(64*H+2*32*H+64*32*32),
        "expert8":16*2*(64*H+2*64*8*H),"expert32":16*2*(64*H+2*64*32*H)}
    summaries={}
    for name in byte_counts:
        v=[r[name] for r in result.values()]
        summaries[name]=dict(SSE_ratio=sum(i["return_SSE"] for i in v)/sum(i["baseline_return_SSE"] for i in v),
                   R2=1-sum(i["residual_SSE"] for i in v)/sum(i["centered_SST"] for i in v),
                   projected_all16_BF16_bytes=byte_counts[name])
    save(RESULT/"budget_controls.json",dict(layers=result,summary=summaries,
            scope="Post-screen descriptive controls on original development layers 3,8,15 only. No selection or final-access."))
if __name__=="__main__":main()

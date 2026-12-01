"""Phase 5 rank-isolated protocol with a single home expansion per token.

The stage retains the same routing, ownership, transport, sender authentication and history.
Only the owner factor construction and final reduction differ from the sealed stage.
"""
import numpy as np
import torch
from shared import route_plan,dispatch_pack,dispatch_unpack,check_dispatch,route_slots,private_expert_sum,prediction,compact_slot,nbytes,u16
from dist_runner import peer_counts,exchange,index_returns,emptywire

def factors(h,e,g,p,row):
    x=(h.float()@p['V'].float())[row];bias=h.new_zeros((len(row),h.shape[1]),dtype=torch.float32)
    for j in range(e.shape[1]):bias+=p['b'][e[:,j]].float()*g[:,j,None].float()
    z=torch.zeros_like(x);ix=e.argsort(dim=1,stable=True);es=e.gather(1,ix);gs=g.gather(1,ix)
    for j in range(e.shape[1]):
        z+=torch.bmm(x[:,None,:],p['C'][es[:,j]].float()).squeeze(1)*gs[:,j,None].float()
    return bias,z

def combine(codec,wire,index,local,bias,z,U):
    if wire.is_cuda:
        # Residual decode with a null predictor pointer, using the exact device ABI; no zero-filled full-width buffer.
        res=torch.empty((len(wire),local.shape[1]),dtype=torch.float32,device=local.device)
        codec._launch('decode_returns',len(wire),(wire,None,np.int32(local.shape[1]),codec.book,codec.signs,res))
    else:res=codec.decode(wire)
    f=wire[:,14];alpha=torch.where((f&4)!=0,0.,torch.where((f&8)!=0,.5,1.))
    vals=local.float();lat=torch.zeros(len(index),U.shape[0],device=local.device)
    for peer in range(index.shape[1]):
        ix=index[:,peer].long();mask=ix>=0
        # Static zero sentinel avoids data-dependent boolean indexing and host synchronization on CUDA.
        # A separate fast empty-packet path covers zero in-traffic ranks.
        if len(wire):
            pick=ix.clamp_min(0);a=alpha[pick]*mask
            vals+=res[pick]*mask[:,None]+bias[pick]*a[:,None]
            lat+=z[pick]*a[:,None]
    return (vals+lat@U.float()).bfloat16()
def stage(codec,name,state,f,p,l,rank,world,E,timer,reorder,check,expert_fn=None):
    x,e,g,tokens=f["h"],f["ids"],f["gates"],f["tokens"];d=x.shape[1]
    row,peer,es,gs,ks=timer.call("route_group",route_plan,tokens,e,g,rank,world,E,reorder,l)
    planned=tokens[row]
    send=timer.call("dispatch_pack",dispatch_pack,planned,peer,es,gs,ks,x[row],rank,l)
    src,dst=timer.call("count_exchange_sync",peer_counts,peer,world)
    inc=timer.call("dispatch_all_to_all",exchange,send,src,dst)
    ti,ss,ho,ei,gi,ki,hi=timer.call("dispatch_unpack",dispatch_unpack,inc,d)
    if check:
        check_dispatch(inc,ti,ss,ho,ei,gi,ki,hi,l,rank,world,E)
        active=torch.arange(e.shape[1],device=x.device)<ki[:,None]
        query=(ti[:,None]*E+ei)[active];private=f["expert_key"]
        if len(query):
            assert len(private) and torch.equal(private[torch.searchsorted(private,query)],query)
        rt=dispatch_unpack(send,d)
        assert all(torch.equal(a,b) for a,b in zip((planned,peer,es,gs,ks,x[row]),(rt[0],rt[1],rt[3],rt[4],rt[5],rt[6])))
    ep,gp,_=route_slots(e,g,e.long()//(E//world)==rank)
    if expert_fn is None:
        orig=timer.call("local_expert_output_replay_and_gate",private_expert_sum,ti,ei,gi,f,E)
        local=timer.call("home_owned_output_replay_and_gate",private_expert_sum,tokens,ep,gp,f,E)
    else:
        values=timer.call("native_rank_owned_expert_mlp_and_gate",expert_fn,torch.cat((hi,x)),
                          torch.cat((ei,ep)),torch.cat((gi,gp)))
        orig,local=values.split((len(hi),len(x)))
    predicted=name.startswith("shared32") or name in ("fp32_predict","zero_gain")
    sp=hp=None
    if predicted:
        sp=timer.call("sender_predict",prediction,hi,ei,gi,p)
        bias,z=timer.call("home_latents",factors,x,es,gs,p,row)
        hp=bias+z@p["U"].float() if check else None
    slots=compact_slot(ti,rank,world)
    if check and hasattr(codec,"validate_plan"):
        codec.validate_plan(ti.int(),ss.int(),slots,state)
    if len(orig):
        res=timer.call("encode_pack_update",codec.encode,orig,ti.int(),ss.int(),l,prediction=sp,
                       state=state,slots=slots,return_local=check)
        wire,q=res if check else (res,None)
    else:wire,q=emptywire(x,codec),x.new_empty((0,d)).float()
    # Group by destination. Hash within each bucket deliberately disagrees with dispatch order.
    order=ti.argsort(descending=reorder,stable=True)
    order=order[ho[order].argsort(stable=True)]
    incoming=timer.call("return_all_to_all",exchange,wire[order],dst,src)
    pix,back=timer.call("return_associate",index_returns,incoming,world,rank,len(x),planned,peer,x.device,check)
    pred=hp[back] if hp is not None else None
    hids=torch.full((len(tokens),),rank,dtype=torch.int32,device=x.device)
    combined=timer.call("decode_owner_rank_sum_combine",combine,codec,incoming,pix,local,bias[back],z[back],p["U"])
    stats=dict(outbound_dispatch_bytes=nbytes(send),outbound_return_bytes=nbytes(wire),
        outbound_logical_dispatch_bytes=len(peer)*(16+2*d)+3*int(ks.sum()) if check else None,
        count_exchange_user_bytes=(world-1)*8,remote_receives=len(incoming),remote_sends=len(wire))
    if check:
        assert (incoming[:,8]==l).all() and (u16(incoming,12)==d).all()
        if len(wire):
            assert torch.equal(codec.decode(wire,prediction=torch.zeros_like(sp) if predicted else None),q)
        # Audit endpoint agreement using a separate, unmeasured exchange. No audits enter timing/cohort bytes.
        a=torch.cat([wire[order,:8],(sp[order] if predicted else orig[order].float()).contiguous().view(torch.uint8)],1) if predicted else None
        if predicted:
            pa=exchange(a,dst,src)
            assert torch.equal(pa[:,:8],incoming[:,:8])
            diff=(pa[:,8:].contiguous().view(torch.float32)-pred).abs()
            maxerr=diff.max().item() if diff.numel() else 0.
            maxp=pred.abs().max().item() if pred.numel() else 0.
            assert maxerr<=3.e-5*(1+maxp),(maxerr,maxp)
            stats["endpoint_max_abs"]=maxerr
        stats["local_output_fp32_norm"]=float(combined.float().norm())
    return combined,incoming,stats


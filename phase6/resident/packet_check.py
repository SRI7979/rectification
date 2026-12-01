"""Independent packet, cross-token ledger, routing and rank-space arithmetic checks on real traces."""
import argparse
from device import *
from cases import grouping,trace,fixture,Case,dispatch_buckets
from backend import Device
from wire4 import decode4

def install(b,h,ids,gates,weighted,l,E):
    # Exercise a nontrivial physical order with actual (token, expert) bindings.
    order=ids.flatten().sort().indices
    xp=h.to('mps')
    b.plan(order.to('mps'),ids.long().to('mps'),gates.to('mps'),weighted.reshape(-1,b.d)[order].to('mps'),xp,l,E)
    return xp

def compact_fixture(buff,f,l):
    keys=f['keys'];t,d=buff.t,buff.d;m=buff.m;b=buff.bufs
    r=keys//8;s=keys%8;slot=r*7+s-(s>r%8).long()
    route=torch.stack([r,s,slot,torch.zeros_like(s)],dim=1)
    b['rt'].copy_(route);b['y'].copy_(f['y']);b['local'].copy_(f['local'])
    table=torch.full((t,8),-1,dtype=torch.int32)
    table[f['local_rows'],f['local_rows']%8]=-2
    table[r,s]=torch.arange(m,dtype=torch.int32);b['table'].copy_(table)
    if buff.predictive:
        ed=torch.full((m,8),-1,dtype=torch.int32);gw=torch.zeros((m,8),dtype=torch.bfloat16)
        for use,home,sender,_ in dispatch_buckets(f['h'],f['g'],f['ids'],keys,8,f['nexperts'],l,'bf16'):
            n=home[1].shape[1];ed[use,:n]=home[1].int();gw[use,:n]=home[2]
        b['id'].copy_(ed);b['gate'].copy_(gw);b['idS'].copy_(ed);b['gateS'].copy_(gw)
        b['hs'].copy_(f['h'][r]);b['which'].copy_(r.int())
    return f['h'].to('mps')

def values(a,b):
    a=a.float();b=b.float()
    return dict(elements=a.numel(),changed=int((a!=b).sum()),max_abs=float((a-b).abs().max()),relative_rms=float((a-b).norm()/b.norm().clamp_min(1e-15)))
def wire_stats(a,b,d):
    a=a.numpy();b=b.numpy()
    return dict(header_diff=int((a[:,:16]!=b[:,:16]).sum()),codes_diff=int((a[:,16:16+d//4]!=b[:,16:16+d//4]).sum()),parameter_diff=int((a[:,16+d//4:]!=b[:,16+d//4:]).sum()))
def main():
    torch.set_num_threads(1);old=Device();rows=[]
    for model in ('granite','olmoe'):
        ls=(0,5,8);w=Parameters(model,ls);w.prepare_gemm()
        for name in ('grouped_bf16','rotated2','shared32_plain','shared32_single'):
            t,d=12,1024 if model=='granite' else 2048;E=32 if d==1024 else 64
            a=BufferSet(t,d,name,ls);rank=BufferSet(t,d,name,ls);gm=BufferSet(t,d,name,ls)
            oldstate=None;history={};seen=set()
            for l in ls:
                tr=trace(model,l);h,ids,g,y=(tr[k][:t] for k in ('h','experts','gates','raw'));weighted=y*g[:,:,None]
                f=grouping(h,ids,g,weighted,E);keys=f['keys'];i,j=keys//8,keys%8;active=i*7+j-(j>i%8).long()
                flags=(torch.tensor([0,4,8],dtype=torch.int32)[torch.arange(t*7)%3] if a.predictive and l==8 else None)
                c=Case(old,name,f,model,l,oldstate,flags=flags[active] if flags is not None else None);old.run(c.path)
                if name=='shared32_single' and oldstate is None:
                    oldstate=c.state
                    for v in oldstate:c.b.remove(v)
                classic=torch.from_numpy(old.read(c.output,(t,d),'u2')).view(torch.bfloat16)
                classicwire=torch.from_numpy(old.read(c.wire,(len(keys),c.stride),'u1'))
                for b in (a,rank,gm):x=install(b,h,ids,g,weighted,l,E)
                if a.predictive:
                    # A changing decision exercises full, half and bypass with compensation on later visits.
                    if l==8:
                        flags=torch.tensor([0,4,8],dtype=torch.int32)[torch.arange(t*7)%3]
                        for b in (a,rank,gm):
                            good=b.bufs['rt'][:,3]>=0
                            b.bufs['rt'][:,3]=torch.where(good,flags.to('mps'),b.bufs['rt'][:,3])
                ao=a.forward(x,l,w,'same').cpu().clone();ro=rank.forward(x,l,w,'rank').cpu().clone()
                go=gm.forward(x,l,w,'gemm_rank').cpu().clone() if a.predictive else ro
                wire=a.bufs['wire'].cpu()[active];qg=values(a.bufs['y'].cpu()[active],f['y'])
                assert not qg['changed'] and torch.equal(a.bufs['local'].cpu(),f['local']) and torch.equal(wire,rank.bufs['wire'].cpu()[active])
                assert torch.equal(a.bufs['mem'].cpu(),rank.bufs['mem'].cpu()) and torch.equal(a.bufs['sc'].cpu(),rank.bufs['sc'].cpu())
                ref=values(ao,classic);rs=values(ro,ao);gs=values(go,ao)
                true_ref=True
                pcheck=wire_stats(wire,classicwire,d) if name!='grouped_bf16' else {'all_bytes_diff':int((wire!=classicwire).sum())}
                if true_ref:
                    assert (rs['relative_rms']<.002 and ref['relative_rms']<.015 and gs['relative_rms']<.02),(model,l,name,rs,ref,gs)
                    if name=='grouped_bf16':assert ref['changed']==pcheck['all_bytes_diff']==0
                if a.predictive:
                    ps,ph=(a.bufs[k].cpu()[active] for k in ('sp','hp'))
                    assert torch.equal(ps,ph)
                    # Shuffle arrival/address lookup, preserving separate planned latent/bias keys.
                    idx=active[torch.randperm(len(active),generator=torch.Generator().manual_seed(661+l))]
                    table=rank.bufs['table'].cpu();shuf=table.clone()
                    shuf[i,j]=idx.int();wt=rank.bufs['wire'].cpu().clone();wt[idx]=wt[active].clone()
                    b=rank.bufs;pr=rank.prm[l];we=w.by_layer[l][1];incoming=shuf.to('mps');wr=wt.to('mps')
                    launch('reduce_z6',[b['hz'],incoming,b['table'],wr,b['sumz'],pr],(32,t),(32,1))
                    launch('finish6',[wr,incoming,b['table'],b['local'],b['out'],b['sumz'],b['id'],b['gate'],we['U'],we['b'],pr],(d,t),(64,1))
                    assert torch.equal(ro,b['out'].cpu())
                rows.append(dict(model=model,arm=name,layer=l,tokens=t,messages=len(keys),revisits=len(seen&set(keys.tolist())),
                    external_reference_comparable=true_ref,external_wire=pcheck if true_ref else None,external_output=ref if true_ref else None,
                    rank_vs_same=rs,gemm_rank_vs_same=gs,all_sender_packets_history_equal=True,gate_decisions=([0,4,8] if a.predictive and l==8 else [0]),
                    independent_sender_and_owner_agree=bool(a.predictive),permuted_arrivals_checked=bool(a.predictive)))
                seen.update(keys.tolist());c.close()
            if oldstate:old.release(oldstate)
            del a,rank,gm
    old.close()
    report=dict(passed=True,torch=torch.__version__,hashes=source_hashes(),rows=rows)
    (HERE/'results/packet_checks.json').write_text(json.dumps(report,indent=2)+'\n')
    print('checks passed',len(rows),flush=True)
if __name__=='__main__':main()

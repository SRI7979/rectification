"""Targeted active/empty return, reset and token-isolation checks on device."""
from packet_check import install
from device import *
from cases import trace
def main():
    torch.set_num_threads(1);t=6;d=2048;E=64;l=0;ls=(0,);w=Parameters('olmoe',ls);w.prepare_gemm()
    tr=trace('olmoe',l);h,ids,g,y=[tr[k][:t] for k in ('h','experts','gates','raw')];weighted=g[:,:,None]*y
    result=[]
    for mode in ('same','rank','gemm_rank'):
        b=BufferSet(t,d,'shared32_single',ls)
        def call(experts,raw):
            x=install(b,h,experts,g,raw,l,E);out=b.forward(x,l,w,mode).cpu().clone()
            active=b.bufs['rt'][:,3].cpu()>=0;wire=b.bufs['wire'].cpu()
            return out,active,wire,b.bufs['mem'].cpu().clone(),b.bufs['sc'].cpu().clone()
        local_ids=torch.arange(t)[:,None]*8+torch.arange(8)[None,:]
        local,active,_,mem,sc=call(local_ids,weighted)
        assert not active.any() and not mem.any() and not sc.any()
        assert torch.equal(local,weighted.float().sum(1).bfloat16())
        ref,active,wire,mem,sc=call(ids,weighted);again=call(ids,weighted)
        assert active.any() and (mem!=0).any()
        b.reset();reset,_,wire2,mem2,sc2=call(ids,weighted)
        assert torch.equal(reset,ref) and torch.equal(wire2[active],wire[active]) and torch.equal(mem,mem2) and torch.equal(sc,sc2)
        b.reset()
        perturb=weighted.clone();perturb[0]*=3.
        other,_,wire3,mem3,sc3=call(ids,perturb)
        mask=active.clone();mask[:7]=False
        assert torch.equal(ref[1:],other[1:]) and torch.equal(wire[mask],wire3[mask])
        assert torch.equal(mem.reshape(t,7,d)[1:],mem3.reshape(t,7,d)[1:]) and torch.equal(sc.reshape(t,7,-1)[1:],sc3.reshape(t,7,-1)[1:])
        assert not torch.equal(ref[0],other[0])
        result.append(dict(mode=mode,tokens=t,active=int(active.sum()),repeat_changed_packets=int((again[2][active]!=wire[active]).any(1).sum()),empty_exact=True,reset_exact=True,
                           unchanged_distinct_tokens=t-1,unchanged_remote_rows=int(mask.sum())))
    (HERE/'results/isolation.json').write_text(json.dumps(dict(rows=result,hashes=source_hashes()),indent=2)+'\n')
if __name__=='__main__':main()

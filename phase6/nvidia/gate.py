"""Check the exact implementation on the requested execution backend before allowing a timing run."""
import argparse,json,sys
from pathlib import Path
import torch,numpy as np
from safetensors.torch import load_file
from device_codec import Phase6Codec,Host6,HERE,ROOT,P5,MODES,normalize_device,sha,build_id
sys.path.insert(0,str(ROOT/'phase4'))
from study4 import wide,fitted,dual,single,cr
from wire4 import encode4,decode4
from dataclasses import replace
from common import Store
def run(device):
    gpu=device.type=='cuda';fixture=P5/'cuda_results/captured.safetensors';d=load_file(str(fixture));torch.set_num_threads(1)
    keys=torch.tensor(json.loads((P5/'cuda_results/fixture.json').read_text())['keys'],dtype=torch.long)
    token=(keys//8).int();send=(keys%8).int();slots=(token*7+send-(send>token%8).int()).int()
    pos=int(token.max())+1;tD=token.to(device);sD=send.to(device);rows=[]
    for name,cfg in MODES.items():
        c=(Phase6Codec if gpu else Host6)(name,2048,8,device)
        a=wide if cfg.symmetric else replace(fitted,bits=cfg.bits,group=cfg.group,rot=cfg.rotation)
        a=dual(a) if cfg.history==2 else (single(a,cfg.beta) if cfg.history else a)
        st=c.state(pos*7);c.validate_plan(tD,sD,slots.to(device),st)
        reference=[Store('q8',pos,8,2048) for _ in range(cfg.history)]
        digest=[];saved=[];ss=yy=0.;bankerr=0.;maxdecode=0.;diffbytes=iterbytes=0
        for rep in range(2):
            st.reset()
            if rep:reference=[Store('q8',pos,8,2048) for _ in range(cfg.history)]
            for j,layer in enumerate((0,3,8)):
                y=d['y_'+str(layer)].bfloat16().float();pred=d['p_'+str(layer)].float() if cfg.predictive else torch.zeros_like(y)
                old=[r.get(keys) for r in reference]
                z=.35*old[0]+.65*old[1] if len(old)==2 else (old[0] if old else 0)
                u=y-pred+.75*z;oracle=encode4(u,a,token,send,layer);raw=decode4(oracle,a,2048,layer)
                for b,r in enumerate(reference):
                    beta=(.7,.3)[b] if cfg.history==2 else cfg.beta
                    r.put(keys,beta*old[b]+(1-beta)*(u-raw))
                p=pred.to(device) if cfg.predictive else None
                wire,local=c.encode(y.to(device),tD,sD,layer,prediction=p,state=st,slots=slots.to(device),return_local=True)
                recv=c.decode(wire,prediction=p).cpu()
                wirecpu=wire.cpu().numpy();same=decode4(wirecpu,a,2048,layer)
                assert (wirecpu[:,:16]==oracle[:,:16]).all() and wirecpu.shape==oracle.shape
                assert torch.allclose(local.cpu(),same,rtol=4e-5,atol=2e-5) and torch.equal(recv,(local+(p if p is not None else 0)).cpu())
                # Independent arrival permutation, home index and grouped BF16 output.
                pix=torch.full((pos,8),-1,dtype=torch.int32);order=torch.arange(len(keys)-1,-1,-1)
                pix[token.long()[order],send.long()[order]]=torch.arange(len(keys),dtype=torch.int32)
                own=torch.zeros(pos,2048,dtype=torch.bfloat16,device=device)
                out=c.combine(wire[order.to(device)],pix.to(device),own,prediction=p[order.to(device)] if p is not None else None)
                exp=torch.zeros(pos,2048).index_add_(0,token.long(),recv).bfloat16()
                assert torch.equal(out.cpu(),exp)
                if rep==0:
                    saved.append(wirecpu.copy());diffbytes+=int((wirecpu!=oracle).sum());iterbytes+=oracle.size
                    ss+=float((local.cpu()-raw).double().square().sum());yy+=float(raw.double().square().sum())
                    maxdecode=max(maxdecode,float((local.cpu()-same).abs().max()))
                    for b,r in enumerate(reference):
                        q,sc=st.arrays[2*b:2*b+2];actual=(q.cpu()[slots.long()].view(-1,32,64).float()*sc.cpu()[slots.long(),:,None]).reshape(-1,2048)
                        bankerr=max(bankerr,((actual-r.get(keys)).norm()/r.get(keys).norm().clamp_min(1e-12)).item())
                else:assert np.array_equal(saved[j],wirecpu)
        inactive=torch.ones(pos*7,dtype=torch.bool,device=device)
        inactive[slots.long().to(device)]=False
        assert inactive.any() and all(torch.count_nonzero(bank[inactive])==0 for bank in st.arrays)
        err=(ss/max(yy,1e-20))**.5
        assert err<=0.015 and bankerr<=.12,(name,err,bankerr)
        rows.append(dict(arm=name,actual_packet_bytes=c.packet_bytes,remote_records=2*3*len(keys),wire_bytes_single_pass=iterbytes,
            differing_bytes_vs_dense_cpu=diffbytes,reconstructed_relative_rms=err,peak_history_relative_l2_vs_dense_cpu=bankerr,
            exact_metadata=True,exact_reset=True,exact_shuffled_combine=True,untouched_slots=int(inactive.sum()) if st.arrays else 0,same_packet_max_abs=maxdecode))
    return dict(passed=True,backend=str(device),gpu=torch.cuda.get_device_name(device) if gpu else None,sm=list(torch.cuda.get_device_capability(device)) if gpu else None,
        source=build_id(),fixture=sha(fixture),torch=str(torch.__version__),rows=rows)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--device',default='cpu');p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    x=run(normalize_device(a.device));a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(x,indent=2)+'\n')

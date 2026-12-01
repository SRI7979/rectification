"""Two-process regression for independently transported live shadow returns. No pretrained checkpoint."""
import argparse
import os
from pathlib import Path

import torch
import torch.distributed as dist

import live_shadow
from live_shadow import adapter, sha, save_json
import dist_runner
from dist_runner import Timer


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    assert int(os.environ['WORLD_SIZE'])==2 and not a.output.exists()
    torch.set_num_threads(1);rank=int(os.environ['RANK'])
    dist.init_process_group('gloo')
    try:
        adapter.register();created={};live_shadow.install(created)
        W=256;D=32;E=16;n=3
        params={};gen=torch.Generator().manual_seed(44221)
        for k,shape in [('V',(W,D)),('C',(E,D,D)),('U',(D,W)),('b',(E,W))]:
            params[k]=(torch.randn(shape,generator=gen)*.003).bfloat16()
        def private(h,e,g):
            # Makes local and remote terms cancel; small wire scale/offset errors become observable at home.
            return torch.where(g.sum(1,keepdim=True)>.5,1.,-1.).expand(-1,W).bfloat16()
        reports={}
        for case,name,flip in [('ordinary','fitted2',0),('bf16','grouped_bf16',0),('history','shared32_single',0),
                               ('owner','shared32_single_owner',0),('one_offset_unit','fitted2',1),('diluted_layer','fitted2',8)]:
            c=dist_runner.CpuCodec(name,W,2)
            original=c.subject.encode
            def fault(y,tokens,senders,layer,**kwargs):
                packed=original(y,tokens,senders,layer,**kwargs)
                if rank==1 and flip and layer==0 and c.forwards==1:
                    packed=packed.clone()
                    # First byte of the final FP16 group offset; flip an exact low mantissa bit.
                    packed[0,-2]^=flip
                return packed
            c.subject.encode=fault
            for k in range(2):
                state=c.state(n)
                for l in range(4):
                    remote=(l<2 or (l==2 and rank==0))
                    if remote:
                        e=torch.cat((torch.arange(4)+8*(1-rank),torch.arange(4)+8*rank))
                        g=torch.tensor([.1875]*4+[.0625]*4,dtype=torch.bfloat16)
                    else:
                        e=torch.arange(8)+8*rank;g=torch.full((8,),.125,dtype=torch.bfloat16)
                    frame=dict(h=(torch.arange(n*W).reshape(n,W)%11).bfloat16(),ids=e.repeat(n,1),gates=g.repeat(n,1),
                               tokens=torch.arange(n)*2+rank)
                    dist_runner.stage(c,name,state,frame,params if name.startswith('shared32') else None,l,rank,2,E,
                                      Timer(torch.device('cpu')),reorder=bool(k),check=False,expert_fn=private)
            s=c.report();reports[case]=s
        all_ranks=[None,None];dist.all_gather_object(all_ranks,reports)
        for name in ('ordinary','bf16','history','owner'):
            for rank_report in all_ranks:
                s=rank_report[name]
                assert s['passed'] and s['changed_bytes']==0 and len(s['layer_checks'])==8 and s['forwards']==2
        for name in ('one_offset_unit','diluted_layer'):
            sender=all_ranks[1][name];home=all_ranks[0][name]
            assert sender['changed_bytes']==1 and sender['bad_header']==0
            assert all(s[name]['bad_same_packet_output']==0 for s in all_ranks)
            assert home['bad_output']>0 and not home['passed'] and sender['decoded_relative_rmse']<1e-3
        assert all_ranks[1]['one_offset_unit']['worst_layer_relative_rmse']<1e-3
        assert all_ranks[1]['diluted_layer']['worst_layer_relative_rmse']>1e-3 and not all_ranks[1]['diluted_layer']['passed']
        if rank==0:
            save_json(a.output,dict(passed=True,scope='Two CPU/Gloo processes, deterministic cancelling expert surrogate, 256 coordinates, no checkpoint.',
                sources=live_shadow.provenance()|{str(Path(__file__).resolve().relative_to(adapter.ROOT)):sha(__file__)},
                cases=list(reports),ranks=all_ranks))
            print('Passed two-rank live shadow regression',flush=True)
    finally:dist.destroy_process_group()
if __name__=='__main__':main()

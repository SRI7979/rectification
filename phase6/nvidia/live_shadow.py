"""Untimed numerical gate on a live sharded model, with an independently transported CPU-encoded stream."""
import argparse
import math
import os
import sys
from pathlib import Path

import torch

import adapter
from device_codec import HERE, sha
from dist_runner import CpuCodec, exchange, peer_counts
from shared import prediction, route_plan, u16, u32, read, save_json

RMS_LIMIT = 1e-3
COUNTS = ('records','bytes','changed_bytes','bad_header','reference_received_records','reference_received_bytes',
          'output_elements','bad_output','bad_same_packet_output','error_sse','reference_sse')


def cpu(tensor):
    return None if tensor is None else tensor.detach().cpu()


def rms(s):
    return math.sqrt(s['error_sse']/max(s['reference_sse'], 1e-30))


def bad_coordinates(actual, expected, exact):
    observed, ref = cpu(actual).float(), cpu(expected).float()
    if not torch.isfinite(observed).all() or not torch.isfinite(ref).all():
        raise FloatingPointError('Nonfinite live combined output')
    if exact:
        return int((observed!=ref).sum())
    spacing = ref.abs().bfloat16().nextafter(torch.full_like(ref,float('inf')).bfloat16()).float()-ref.abs()
    tolerance = spacing.clamp_min(3e-7)+3e-6*ref.abs().amax(dim=1,keepdim=True)
    return int(((observed-ref).abs()>tolerance).sum())


def provenance():
    return {str(p.relative_to(adapter.ROOT)):sha(p) for p in
            [Path(__file__).resolve(),HERE/'adapter.py',HERE/'owner.py',adapter.P5/'dist/dist_runner.py',
             adapter.P5/'dist/shared.py',adapter.P5/'dist/inference.py']}


class Shadow:
    def __init__(self, subject, name, width, world):
        self.subject, self.name, self.width, self.world = subject, name, width, world
        self.reference = CpuCodec(name,width,world)
        self.layers = []
        self.forwards = 0

    def __getattr__(self,name):
        return getattr(self.subject,name)

    def state(self,capacity):
        self.local_state = self.reference.state(capacity)
        self.forwards += 1
        return self.subject.state(capacity)

    def start_layer(self,layer,rank):
        self.rank = rank
        self.cell = dict(forward=self.forwards-1,layer=layer,**dict.fromkeys(COUNTS,0))
        self.outgoing = torch.empty((0,self.reference.packet_bytes),dtype=torch.uint8)
        self.local = None

    def encode(self,y,tokens,senders,layer,*,state,slots,prediction=None,return_local=False):
        actual = self.subject.encode(y,tokens,senders,layer,state=state,slots=slots,prediction=prediction,return_local=return_local)
        wire = cpu(actual[0] if return_local else actual)
        ref_tokens = cpu(tokens).long()
        token_homes = ref_tokens % self.world
        assert (token_homes!=self.rank).all() and (cpu(senders)==self.rank).all()
        ref_slots = (ref_tokens//self.world)*(self.world-1)+token_homes-(token_homes>self.rank).long()
        self.outgoing = self.reference.encode(cpu(y),ref_tokens,cpu(senders),layer,
                                             prediction=cpu(prediction),state=self.local_state,slots=ref_slots)
        expected = self.outgoing
        assert wire.shape==expected.shape and wire.dtype==expected.dtype
        a,b = self.reference.decode(wire).double(),self.reference.decode(expected).double()
        if not torch.isfinite(a).all() or not torch.isfinite(b).all():
            raise FloatingPointError(f'Nonfinite decoded innovation in {self.name}, layer {layer}')
        self.cell.update(error_sse=(a-b).square().sum().item(),reference_sse=b.square().sum().item(),
                         records=len(wire),bytes=wire.nbytes,changed_bytes=int((wire!=expected).sum()),
                         bad_header=int((wire[:,:16]!=expected[:,:16]).sum()))
        return actual

    def same_packet(self,observed,expected,local):
        self.local = cpu(local)
        self.cell['bad_same_packet_output'] = bad_coordinates(observed,expected,self.name=='grouped_bf16')

    def combine(self,wire,indices,local,*,prediction=None,home_ids=None):
        actual = self.subject.combine(wire,indices,local,prediction=prediction,home_ids=home_ids)
        expected = self.reference.combine(cpu(wire),cpu(indices),cpu(local),prediction=cpu(prediction),home_ids=cpu(home_ids))
        self.same_packet(actual,expected,local)
        return actual

    def finish_layer(self,actual,frame,params,layer,rank,nexperts):
        # The candidate's packet bytes, arrival permutation and packet-index table never enter this collective.
        dev = frame['h'].device
        outgoing = self.outgoing.to(dev)
        homes = u16(outgoing,6)
        send,recv = peer_counts(homes,self.world)
        wire = cpu(exchange(outgoing[homes.argsort(stable=True)],send,recv))
        rows,sender,es,gs,_ = route_plan(cpu(frame['tokens']),cpu(frame['ids']),cpu(frame['gates']),
                                        rank,self.world,nexperts,False,layer)
        tokens = cpu(frame['tokens']); plan_keys = tokens[rows]*self.world+sender
        tags,peers = u32(wire,0),u16(wire,4)
        assert (u16(wire,6)==rank).all() and (tags%self.world==rank).all() and (wire[:,8]==layer).all()
        keys = tags*self.world+peers
        order = plan_keys.argsort()
        assert torch.equal(keys.sort().values,plan_keys[order]) and len(keys.unique())==len(keys)
        back = order[torch.searchsorted(plan_keys[order],keys)]
        positions = torch.full((len(tokens),self.world),-1,dtype=torch.int32)
        positions[rows[back],peers] = torch.arange(len(keys),dtype=torch.int32)
        p = None
        if params is not None:
            # Recompute per-message home prediction from dispatch-side inputs using the unfused FP32 rank formula.
            # The owner-factor variant is checked against the unfused per-message expansion here as well.
            p = prediction(cpu(frame['h']),es,gs,{k:cpu(v) for k,v in params.items()},rows)[back]
        independently_combined = self.reference.combine(wire,positions,self.local,prediction=p,home_ids=tokens%self.world)
        self.cell.update(reference_received_records=len(wire),reference_received_bytes=wire.nbytes,
                         output_elements=independently_combined.numel(),
                         bad_output=bad_coordinates(actual,independently_combined,self.name=='grouped_bf16'))
        self.cell['decoded_relative_rmse'] = rms(self.cell)
        self.layers.append(self.cell)
        self.local = self.outgoing = None

    def report(self):
        totals = {k:sum(v[k] for v in self.layers) for k in COUNTS}
        by_forward=[]
        for i in range(self.forwards):
            rows=[s for s in self.layers if s['forward']==i]
            assert [s['layer'] for s in rows]==list(range(len(rows))) and rows
            f={k:sum(s[k] for s in rows) for k in COUNTS}
            by_forward.append(f|dict(forward=i,layers=len(rows),decoded_relative_rmse=rms(f)))
        worst=max((c['decoded_relative_rmse'] for c in self.layers),default=float('inf'))
        complete=bool(self.layers and totals['output_elements'] and by_forward)
        passed=bool(complete and totals['bad_header']==totals['bad_output']==totals['bad_same_packet_output']==0 and
                    (self.name!='grouped_bf16' or totals['changed_bytes']==0) and worst<=RMS_LIMIT and
                    all(c['decoded_relative_rmse']<=RMS_LIMIT for c in by_forward))
        return totals|dict(forwards=self.forwards,decoded_relative_rmse=rms(totals),worst_layer_relative_rmse=worst,
                           pass_by_forward=by_forward,layer_checks=self.layers,passed=passed)


def install(records):
    import owner
    import cuda_codec
    import dist_runner
    original_stage,reduce_owner=dist_runner.stage,owner.combine
    def checked(factory):
        def make(name,width,world,*args,**kwargs):
            codec=Shadow(factory(name,width,world,*args,**kwargs),name,width,world)
            records[name]=codec
            return codec
        return make
    def checked_owner(codec,wire,indices,local,bias,z,U):
        observed=reduce_owner(codec.subject,wire,indices,local,bias,z,U)
        expected=reduce_owner(codec.reference,*map(cpu,(wire,indices,local,bias,z,U)))
        codec.same_packet(observed,expected,local)
        return observed
    def checked_stage(codec,name,state,f,p,l,rank,world,E,timer,reorder,check,expert_fn=None):
        if isinstance(codec,Shadow):
            codec.start_layer(l,rank)
        ans=original_stage(codec,name,state,f,p,l,rank,world,E,timer,reorder,check,expert_fn=expert_fn)
        if isinstance(codec,Shadow):
            codec.finish_layer(ans[0],f,p,l,rank,E)
        return ans
    owner.combine=checked_owner
    dist_runner.stage=checked_stage
    dist_runner.CpuCodec=checked(dist_runner.CpuCodec)
    cuda_codec.CudaCodec=checked(cuda_codec.CudaCodec)


def check_live():
    if 'bench' in sys.argv or '--out' not in sys.argv:
        raise ValueError('The shadow gate accepts live quality mode only')
    out=Path(sys.argv[sys.argv.index('--out')+1])
    rank=int(os.environ['RANK']);records={};original=adapter.register
    def register():
        original()
        install(records)
    adapter.register=register
    sys.argv[1]='live'
    adapter.main()
    save_json(out/f'shadow{rank}.json',dict(source=sha(__file__),sources=provenance(),rank=rank,
              rank_report_sha256=sha(out/f'rank{rank}.json'),metrics={k:v.report() for k,v in records.items()}))


def eligible(folder,destination):
    reports=sorted(folder.glob('shadow*.json'))
    assert reports
    cfg=read(folder/'rank0.json')['settings']
    world=cfg['world'];nlayer={'olmoe':16,'granite':24}[cfg['model']]
    assert len(reports)==world
    all_stats=[read(folder/f'shadow{i}.json') for i in range(world)]
    for i,r in enumerate(all_stats):
        original=folder/f'rank{i}.json';rank=read(original)
        assert r['source']==sha(__file__) and r['sources']==provenance() and r['rank_report_sha256']==sha(original)
        assert r['rank']==i and rank['passed']
        assert all(rank['settings'][k]==cfg[k] for k in ('model','backend','world','generate','ep_gate'))
        for k,s in r['metrics'].items():
            assert k in rank['quality'] and s['forwards']==cfg['generate'] and len(s['layer_checks'])==nlayer*cfg['generate']
    keys=list(all_stats[0]['metrics'])
    assert all(set(r['metrics'])==set(keys) for r in all_stats)
    for k in keys:
        sent=sum(r['metrics'][k]['bytes'] for r in all_stats)
        received=sum(r['metrics'][k]['reference_received_bytes'] for r in all_stats)
        assert sent==received and sent>0
        cells=[s['metrics'][k]['layer_checks'] for s in all_stats]
        for row in zip(*cells,strict=True):
            assert len({(z['forward'],z['layer']) for z in row})==1
            assert sum(z['records'] for z in row)==sum(z['reference_received_records'] for z in row)
            assert sum(z['bytes'] for z in row)==sum(z['reference_received_bytes'] for z in row)
    passed=[k for k in keys if all(r['metrics'][k]['passed'] for r in all_stats)]
    if 'grouped_bf16' not in passed:
        raise ValueError('Grouped BF16 failed the physical live codec gate')
    save_json(destination,dict(cases=passed,rejected=[k for k in keys if k not in passed],world=world,
        source_sha256=provenance(),shadow_sha256=[sha(folder/f'shadow{i}.json') for i in range(world)],
        scope='Reference sender encodes the same live native contributions and sender predictions with independent CPU state. A separate count and packet collective delivers these bytes to the home, which recomputes its per-message predictor and combines in reference order. Gates apply per forward and layer, and the actual-byte receiver is checked separately.'))


if __name__=='__main__':
    if sys.argv[1]=='verify':
        parser=argparse.ArgumentParser()
        parser.add_argument('folder',type=Path)
        parser.add_argument('destination',type=Path)
        args=parser.parse_args(sys.argv[2:])
        eligible(args.folder,args.destination)
    elif sys.argv[1]=='live':
        check_live()
    else:
        raise SystemExit('Choose live or verify')

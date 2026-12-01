"""Two-rank, two-leg packet microbenchmark with private synthetic experts and an independent oracle."""
import argparse
import hashlib
import json
import os
import platform
from pathlib import Path
import random
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

BLOCK = 128
LAYER = 5
SEED = 61649
SLOTS = 2
ARMS = ('bf16_bf16', 'fp8_fp8', 'bf16_cached_plan')
COLUMNS = ('full_host_us', 'dispatch_pack_us', 'dispatch_exchange_us', 'sender_decode_us',
           'private_remote_experts_us', 'return_pack_us', 'return_exchange_us',
           'home_private_expert_and_combine_us')
HEAD = np.dtype([('token', '<u4'), ('peer', '<u2'), ('home', '<u2'),
                 ('layer', 'u1'), ('format', 'u1'), ('slots', 'u1'), ('features', 'u1'),
                 ('width', '<u2'), ('flags', '<u2')])


def row_bytes(width, arm, returning):
    if arm == 'bf16_cached_plan':
        return 2 * width
    payload = 2 * width if arm == 'bf16_bf16' else width + 2 * (width // BLOCK)
    return 16 + (0 if returning else 3*SLOTS) + payload


def rows(layout, rank, n):
    if layout == 'balanced':
        return n
    if layout == 'skew':
        return n if rank == 0 else max(1, n//8)
    return n if rank == 0 else 0


def digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def cpu_bytes(t):
    return t.detach().contiguous().view(torch.uint8).cpu().numpy()


def byteview(t):
    return t.contiguous().view(torch.uint8)


def put_int(target, offset, values, count):
    for byte in range(count):
        target[:, offset+byte] = (values >> (8*byte)).to(torch.uint8)


def packet_tokens(wire):
    fields = wire[:, :4].long()
    return fields[:, 0] | (fields[:, 1] << 8) | (fields[:, 2] << 16) | (fields[:, 3] << 24)


def put_payload(wire, start, x, arm):
    if x.shape[0] == 0:
        return
    if arm == 'bf16_bf16':
        wire[:, start:].copy_(byteview(x))
        return
    n, width = x.shape
    blocks = x.float().reshape(n, width//BLOCK, BLOCK)
    mag = blocks.abs().amax(-1)
    scales = torch.where(mag == 0, 1., (mag / 448.).clamp_min(2**-24)).half()
    q = (blocks / scales.float().unsqueeze(-1)).clamp(-448., 448.).to(torch.float8_e4m3fn)
    wire[:, start:start+width].copy_(q.reshape(n, width).view(torch.uint8))
    wire[:, start+width:].copy_(byteview(scales))


def get_payload(wire, start, width, arm):
    if arm == 'bf16_bf16':
        return wire[:, start:].view(torch.bfloat16)
    q = wire[:, start:start+width].view(torch.float8_e4m3fn).float()
    scales = wire[:, start+width:].view(torch.float16).float()
    blocks = q.reshape(len(wire), width//BLOCK, BLOCK) * scales.unsqueeze(-1)
    return blocks.reshape(len(wire), width).bfloat16()


def reference_payload(x, arm):
    """Independent sign/magnitude grid search and explicit round-to-nearest-even."""
    x = x.cpu().contiguous()
    n, width = x.shape
    if arm in ('bf16_bf16', 'bf16_cached_plan'):
        return cpu_bytes(x), x
    if not n:
        return np.empty((0, width+2*(width//BLOCK)), np.uint8), x
    a = x.float().numpy().reshape(-1, BLOCK)
    levels = np.arange(127, dtype=np.int32)
    exp, mant = levels >> 3, levels & 7
    grid = np.where(exp == 0, mant*2.**-9, (1.+mant/8.)*np.exp2(exp-7)).astype('f4')
    mx = np.max(np.abs(a), axis=1)
    scales = np.where(mx == 0, 1., np.maximum(mx/448., 2**-24)).astype('<f2')
    if not (np.isfinite(scales).all() and np.isfinite(a).all()):
        raise ValueError('Nonfinite value or unrepresentable scale in synthetic fixture')
    normalized = np.abs(a) / scales.astype('f4')[:, None]
    hi = np.minimum(np.searchsorted(grid, normalized), 126)
    lo = np.maximum(hi-1, 0)
    dh, dl = abs(normalized-grid[hi]), abs(normalized-grid[lo])
    idx = np.where((dh < dl) | ((dh == dl) & ((hi & 1) == 0)), hi, lo)
    code = idx.astype('u1') | (np.signbit(a).astype('u1') << 7)
    vals = np.copysign(grid[idx], a) * scales.astype('f4')[:, None]
    body = np.concatenate((code.reshape(n, width), scales.view('u1').reshape(n, -1)), axis=1)
    return body, torch.from_numpy(vals.reshape(n, width)).bfloat16()


def expected_wire(token, peer, ids, gates, x, arm, returning):
    n, width = x.shape
    head = np.zeros(n, dtype=HEAD)
    head['token'] = token.cpu().numpy()
    head['home'] = head['token'] % 2
    head['peer'], head['layer'] = peer, LAYER
    head['format'], head['width'] = (0 if arm == 'bf16_bf16' else 2), width
    head['flags'], head['slots'] = int(returning), 0 if returning else SLOTS
    meta = head.view('u1').reshape(n, 16)
    body, decoded = reference_payload(x, arm)
    if arm == 'bf16_cached_plan':
        return body, decoded
    fields = [meta] if returning else [meta, cpu_bytes(ids.byte()), cpu_bytes(gates)]
    return np.concatenate(fields+[body], axis=1), decoded


def hidden(n, width, rank):
    gen = torch.Generator().manual_seed(SEED+rank)
    h = torch.randn((n, width), generator=gen).bfloat16()
    if n:
        h[0, :BLOCK] = 0
        if width >= 2*BLOCK:
            # Exact midpoint examples with unit block scale; include the signed zero code.
            h[0, BLOCK:BLOCK+9] = torch.tensor([448, -448, -0., .0009765625, -.001953125,
                1.0625, -1.1875, 1.3125, 1.4375], dtype=torch.bfloat16)
    return h


def plan(rank, n, reverse, dev):
    order = torch.arange(n-1, -1, -1, device=dev) if reverse else torch.arange(n, device=dev)
    peer = 1-rank
    swap = order % 2
    ids = torch.stack((2*peer+swap, 2*peer+1-swap), dim=1).byte()
    g = torch.stack((.125+(order%4)*.0625, .375-(order%3)*.03125), dim=1).bfloat16()
    return order*2+rank, ids, g


def private_weights(width, rank, dev):
    gen = torch.Generator().manual_seed(SEED+20+rank)
    def weight(nin, nout):
        return (torch.randn(nout, nin, generator=gen)*nin**-.5).bfloat16().to(dev)
    return [(weight(width, 32), weight(32, width)) for _ in range(SLOTS)]


def expert(x, weights):
    a, b = weights
    return F.linear(F.relu(F.linear(x, a)), b)


class Trial:
    def __init__(self, rank, layout, n, width, arm, reverse, dev):
        self.rank, self.dev, self.width, self.arm = rank, dev, width, arm
        self.cached = arm == 'bf16_cached_plan'
        peer = 1-rank
        local, remote = rows(layout, rank, n), rows(layout, peer, n)
        self.tx, self.rx = [0, 0], [0, 0]
        self.tx[peer], self.rx[peer] = local, remote
        self.h = hidden(local, width, rank).to(dev)
        self.t, self.ids, self.g = plan(rank, local, reverse, dev)
        self.reverse = reverse
        self.weights = private_weights(width, rank, dev)
        self.work = torch.empty_like(self.h)
        self.final = torch.empty_like(self.h)
        if self.cached:
            self.drx = torch.empty((remote,width), dtype=torch.bfloat16, device=dev)
            self.rrx = torch.empty_like(self.h)
            _, self.cached_ids, self.cached_gates = plan(peer, remote, reverse, dev)
            return
        self.dp = 16+3*SLOTS
        def packet(count, returning):
            w = torch.zeros((count, row_bytes(width, arm, returning)), dtype=torch.uint8, device=dev)
            w[:, 8], w[:, 9], w[:, 10] = LAYER, (0 if arm=='bf16_bf16' else 2), (0 if returning else SLOTS)
            w[:, 12], w[:, 13], w[:, 14] = width&255, width>>8, int(returning)
            return w
        self.dtx, self.drx = packet(local, False), packet(remote, False)
        self.rtx, self.rrx = packet(remote, True), packet(local, True)
        # Static split and routing template is reusable for both codecs. Timed paths always pack dynamic data.
        put_int(self.dtx, 0, self.t, 4)
        self.dtx[:, 4], self.dtx[:, 6] = peer, rank
        self.dtx[:, 16:16+SLOTS].copy_(self.ids)
        self.dtx[:, 16+SLOTS:self.dp].copy_(byteview(self.g))

    def run(self, gate=False):
        cuda = self.dev.type=='cuda'
        def stamp():
            if cuda:
                ev = torch.cuda.Event(enable_timing=True)
                ev.record()
                return ev
            return time.perf_counter_ns()
        if cuda:
            torch.cuda.synchronize(self.dev)
        dist.barrier()
        start = time.perf_counter()
        events = [stamp()]
        x = self.h.flip(0) if self.reverse else self.h
        if self.cached:
            self.dtx = x
        else:
            put_payload(self.dtx, self.dp, x, self.arm)
        events.append(stamp())
        dist.all_to_all_single(self.drx, self.dtx, self.rx, self.tx)
        events.append(stamp())
        if self.cached:
            received, ids, gates = self.drx, self.cached_ids, self.cached_gates
        else:
            received = get_payload(self.drx, self.dp, self.width, self.arm)
            ids = self.drx[:, 16:16+SLOTS]
            gates = self.drx[:, 16+SLOTS:self.dp].view(torch.bfloat16)
        g0 = torch.where(ids[:, 0] == self.rank*2, gates[:, 0], gates[:, 1])
        g1 = torch.where(ids[:, 0] == self.rank*2, gates[:, 1], gates[:, 0])
        events.append(stamp())
        y0 = expert(received, self.weights[0])*g0[:, None]
        y1 = expert(received, self.weights[1])*g1[:, None]
        y = (y0.float()+y1.float()).bfloat16()
        events.append(stamp())
        if self.cached:
            self.rtx = y
        else:
            self.rtx[:, :8].copy_(self.drx[:, :8])
            put_payload(self.rtx, 16, y, self.arm)
        events.append(stamp())
        dist.all_to_all_single(self.rrx, self.rtx, self.tx, self.rx)
        events.append(stamp())
        if self.cached:
            self.work = self.rrx.flip(0) if self.reverse else self.rrx
        else:
            remote = get_payload(self.rrx, 16, self.width, self.arm)
            ordered = packet_tokens(self.rrx)//2
            self.work.index_copy_(0, ordered, remote)
        local = expert(self.h, self.weights[0]) * .5
        self.final.copy_((local.float()+self.work.float()).bfloat16())
        events.append(stamp())
        if cuda:
            torch.cuda.synchronize(self.dev)
        elapsed = (time.perf_counter()-start)*1e6
        diffs = [a.elapsed_time(b)*1e3 if cuda else (b-a)*1e-3 for a,b in zip(events,events[1:])]
        if gate:
            return self.validate(received, y, local)
        return [elapsed, *diffs]

    def validate(self, received, y, local):
        peer = 1-self.rank
        checks = {}
        expected_tokens, ids, g = plan(peer, sum(self.rx), self.reverse, torch.device('cpu'))
        incoming = hidden(sum(self.rx), self.width, peer)
        if self.reverse:
            incoming = incoming.flip(0)
        expected_dispatch, expected_hidden = expected_wire(expected_tokens,self.rank,ids,g,incoming,self.arm,False)
        checks['dispatch_full_bytes'] = np.array_equal(expected_dispatch, cpu_bytes(self.drx))
        checks['dispatch_receiver_values'] = torch.equal(expected_hidden, received.cpu())
        # Each process owns only its own weights. Independent reference selects by header slot and expert ID.
        eh = expected_hidden.to(self.dev)
        expected_y = torch.zeros_like(eh, dtype=torch.float32)
        for expert_id, weights in enumerate(self.weights, start=self.rank*2):
            values = expert(eh, weights)
            slot = (ids.long()==expert_id).long().argmax(1, keepdim=True)
            expected_y += (values*g.gather(1, slot).to(self.dev)).float()
        expected_y = expected_y.bfloat16()
        checks['weighted_private_group'] = torch.equal(y, expected_y)
        expected_return, corr = expected_wire(expected_tokens,self.rank,ids,g,expected_y,self.arm,True)
        checks['return_full_bytes_at_sender'] = np.array_equal(expected_return,cpu_bytes(self.rtx))
        # Exchange independent oracle arrays only during qualification to test receiver order and final values.
        oracle = torch.empty_like(self.work)
        dist.all_to_all_single(oracle, corr.to(self.dev).contiguous(), self.tx, self.rx)
        home_oracle = oracle.flip(0) if self.reverse else oracle
        checks['return_receiver_values'] = torch.equal(home_oracle,self.work)
        expected_local = expert(self.h, self.weights[0])*.5
        checks['home_combine'] = torch.equal(self.final,(expected_local.float()+home_oracle.float()).bfloat16())
        checks['finite'] = bool(torch.isfinite(self.final).all() and torch.isfinite(expected_y).all())
        result = dict(checks=checks, dispatch_received=digest(expected_dispatch), return_sent=digest(expected_return),
                      return_received=digest(cpu_bytes(self.rrx)), home_output=digest(cpu_bytes(self.final)),
                      tx_dispatch_B=self.dtx.nbytes, tx_return_B=self.rtx.nbytes, home_elements=self.final.numel())
        return result


def summarize(xs):
    a = np.asarray(xs)
    return dict(rank_max_samples=xs, p50=np.median(a,0).tolist(), p95=np.percentile(a,95,axis=0).tolist())


def save(path, data):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x') as f:
        json.dump(data,f,indent=1,allow_nan=False)
        f.write('\n')


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--backend',choices=['nccl','gloo'],required=True)
    p.add_argument('--width',nargs='+',type=int,default=[1024,2048])
    p.add_argument('--messages',nargs='+',type=int,default=[1,128,512])
    p.add_argument('--warmup',type=int,default=3)
    p.add_argument('--reps',type=int,default=11)
    p.add_argument('--gates-only',action='store_true')
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.output.exists() or min(a.messages)<1 or any(w%BLOCK or not 128<=w<=65535 for w in a.width) or a.warmup<1 or a.reps<2:
        p.error('Use fresh output, positive sizes, width a multiple of 128 up to 65535, and at least two measurements.')
    if int(os.environ['WORLD_SIZE'])!=2:
        p.error('Use exactly two ranks')
    widths=list(dict.fromkeys(a.width)); sizes=list(dict.fromkeys(a.messages))
    rank=int(os.environ['RANK'])
    dev=torch.device('cpu')
    torch.set_num_threads(1)
    info=dict(rank=rank,torch=str(torch.__version__),device='cpu',system=platform.platform(),machine=platform.machine(),torch_threads=torch.get_num_threads())
    if a.backend=='nccl':
        dev=torch.device('cuda',int(os.environ['LOCAL_RANK']))
        torch.cuda.set_device(dev);torch.backends.cuda.matmul.allow_tf32=False
        prop=torch.cuda.get_device_properties(dev)
        if prop.major<8 or not torch.cuda.is_bf16_supported():
            raise ValueError('A BF16-capable SM80+ NVIDIA device is required.')
        info.update(device=str(dev),gpu=prop.name,sm=[prop.major,prop.minor],uuid=str(prop.uuid),
                    torch_cuda=torch.version.cuda,nccl=torch.cuda.nccl.version())
    dist.init_process_group(a.backend)
    try:
        devices=[None,None];dist.all_gather_object(devices,info)
        if a.backend=='nccl' and (len({d['uuid'] for d in devices})!=2 or len({d['gpu'] for d in devices})!=1):
            raise ValueError('Use two distinct matching NVIDIA devices')
        gate=[];timings=[];passed=True
        for w in widths:
            for n in sizes:
                layouts=['balanced','empty_one_side']+(['skew'] if n>1 else [])
                for layout in layouts:
                    # Normal and reversed are identical for the one-record case.
                    for rev in ((False,True) if n>1 else (False,)):
                        for arm in ARMS:
                            tr=Trial(rank,layout,n,w,arm,rev,dev);obs=tr.run(gate=True)
                            rr=[None,None];dist.all_gather_object(rr,obs)
                            ok=all(all(r['checks'].values()) and r['return_received']==rr[1-i]['return_sent'] for i,r in enumerate(rr))
                            passed&=ok
                            gate.append(dict(width=w,messages=n,layout=layout,reverse=rev,arm=arm,passed=ok,ranks=rr))
                            del tr
        report=dict(passed=bool(passed),backend=a.backend,devices=devices,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            scope='Synthetic BF16 private 32-wide two-layer experts, two actual isolated processes, two actual single-split exchanges. Fixed known route and split plan.',
            fixed_headers='16 bytes on each leg; 2 expert ids and 2 BF16 gates on dispatch; no wire padding, count exchange, feedback state or predictor.',
            fp8='E4M3FN per 128 values with one FP16 rounded absmax/448 scale, minimum 2^-24, all-zero block scale 1.',
            cached_plan='Additional optimistic BF16 control. Both endpoints already hold ALL gates, IDs, token order and splits. Packed methods carry routing provenance and gates. Same private MLP and BF16 transport dtype.',timing_columns=COLUMNS,warmups=a.warmup,repeats=a.reps,seed=SEED,gates=gate,timings=timings)
        if passed and not a.gates_only:
            rng=random.Random(SEED)
            report['paired_full_host_us']=[]
            shapes=[(w,n,layout) for w in widths for n in sizes for layout in
                    (('balanced','skew') if n>1 else ('balanced',))]
            rng.shuffle(shapes)
            for w,n,layout in shapes:
                trials={k:Trial(rank,layout,n,w,k,False,dev) for k in ARMS}
                cohort={k:[] for k in ARMS}
                # Separate randomized blocks; rotate positions in groups of three and preserve paired blocks.
                def orders(k):
                    first=list(ARMS);result=[]
                    for i in range(k):
                        j=i%len(first)
                        if j==0:rng.shuffle(first)
                        result.append(first[j:]+first[:j])
                    return result
                for schedule,record in ((orders(a.warmup),False),(orders(a.reps),True)):
                    for order in schedule:
                        for arm in order:
                            values=trials[arm].run()
                            v=torch.tensor(values,dtype=torch.float64,device=dev)
                            dist.all_reduce(v,op=dist.ReduceOp.MAX)
                            if record:cohort[arm].append(v.tolist())
                counts=[rows(layout,r,n) for r in (0,1)]
                for arm in ('bf16_bf16','bf16_cached_plan'):
                    delta=np.asarray(cohort['fp8_fp8'])[:,0]-np.asarray(cohort[arm])[:,0]
                    boot=np.random.default_rng(SEED+w+n).choice(delta,size=(3000,len(delta)),replace=True)
                    ci=np.quantile(np.median(boot,axis=1),(.025,.975))
                    report['paired_full_host_us'].append(dict(width=w,messages=n,layout=layout,
                        contrast='fp8_fp8 minus '+arm,median_delta_us=float(np.median(delta)),
                        paired_bootstrap95_median_delta_us=ci.tolist(),order=[order for order in schedule]))
                for arm,samples in cohort.items():
                    timings.append(dict(width=w,messages=n,layout=layout,arm=arm,home_records=counts,
                        bytes_sent_by_rank=[dict(dispatch=counts[r]*row_bytes(w,arm,False),returns=counts[1-r]*row_bytes(w,arm,True)) for r in (0,1)],
                        **summarize(samples)))
        if rank==0:
            save(a.output,report)
            print('Passed',passed,'gates',len(gate),'timed cells',len(timings),'result',a.output,flush=True)
        if not passed:
            raise SystemExit('A two-rank wire, decoder, ownership or final-output gate failed')
    finally:
        dist.destroy_process_group()


if __name__=='__main__':
    main()

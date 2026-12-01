"""Operate only on an existing single host. The default prints a plan and never provisions resources."""
import argparse,importlib.util,json,os,random,subprocess,sys
from pathlib import Path
import torch
from device_codec import HERE,ROOT,sha
from adapter import shared
def rate_arm(role):
    mapping=dict(predictive2='shared32_single',predictive3='shared32_wide_single',stateless3='shared32_wide_stateless',
                 p3predictive3='shared32_p3_single',p3stateless3='shared32_p3_stateless',fitpredict3='shared32_fit3_single',fitpredict4='shared32_fit4_single')
    return mapping[role]
def run(v):
    reservation=v.run
    if v.world not in (2,4,8):raise ValueError('Choose two, four or eight physical GPUs')
    if v.blocks<2 or v.reps<2:raise ValueError('Use multiple randomized timing blocks')
    p=HERE/'adapter.py';f=v.output;arch=v.architecture;freeze=ROOT/'phase6/quality/results/freeze.json'
    if not freeze.exists():raise ValueError('Freeze development choices first')
    plan=json.loads(freeze.read_text())['models'][arch];checks=list(dict.fromkeys(['grouped_bf16','rotated2','wide3_plain','p3_ordinary','fit3_ordinary','p3_cr','phase3_cr','rotated_dual',
        'shared32_plain','shared32_single','shared32_single_owner',rate_arm(plan['primary']),rate_arm(plan['rate_secondaries']['three']),'fit4_ordinary','shared32_fit4_single']))
    print('Candidates:',checks,flush=True);rng=random.Random(61717)
    if reservation:
        if torch.cuda.device_count()<v.world or not torch.distributed.is_nccl_available():raise RuntimeError('Physical CUDA/NCCL allocation missing')
        if f.exists() and any(f.iterdir()):raise ValueError('Select a new output directory')
        f.mkdir(parents=True,exist_ok=True)
        props=[torch.cuda.get_device_properties(i) for i in range(v.world)]
        if any(x.major<8 for x in props) or len({(x.major,x.minor,x.name) for x in props})!=1:raise ValueError('This initial campaign pairs matching SM80+ GPUs')
        topo=subprocess.check_output(['nvidia-smi','topo','-m'],text=True)
        peer=[[i==j or torch.cuda.can_device_access_peer(i,j) for j in range(v.world)] for i in range(v.world)]
        if not all(all(r) for r in peer) and not v.allow_fallback:raise ValueError('P2P unavailable. Inspect topology and use --allow-fallback to measure that path explicitly.')
        shared.save_json(f/'hardware.json',dict(peer=peer,topology=topo,freeze=sha(freeze),torch=str(torch.__version__),cuda=torch.version.cuda,nccl=torch.cuda.nccl.version(),
            cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),devices=[dict(ordinal=i,name=x.name,
                uuid=str(x.uuid) if getattr(x,'uuid',None) is not None else None,
                pci_bus_id=str(x.pci_bus_id) if getattr(x,'pci_bus_id',None) is not None else None,
                major=x.major,minor=x.minor,memory=x.total_memory) for i,x in enumerate(props)],
            libraries={k:importlib.util.find_spec(k) is not None for k in ('deep_ep','flux','tensorrt_llm')},
            driver=subprocess.check_output(['nvidia-smi','--query-gpu=uuid,driver_version,pci.bus_id,name,memory.total','--format=csv'],text=True)))
    trace=f/'fixture';base=f/'phase5_gate.json';rg=f/'eligible_rank_gate.json';dg=f/'device-gates'
    env=os.environ|{'PYTHONDONTWRITEBYTECODE':'1','TOKENIZERS_PARALLELISM':'false','OMP_NUM_THREADS':'1','NCCL_DEBUG':'INFO','NCCL_DEBUG_SUBSYS':'INIT,GRAPH,NET'}
    def call(*args):
        cmd=[str(x) for x in args];print(' '.join(cmd),flush=True)
        if reservation:subprocess.run(cmd,check=True,cwd=ROOT,env=env)
    py=sys.executable;ep=[py,'-B','-m','torch.distributed.run','--standalone',f'--nproc-per-node={v.world}']
    if reservation:
        env['NCCL_DEBUG_FILE']=str(f/'nccl_%h_%p.log')
    call(py,'-B',ROOT/'phase5/cuda_check.py','--device','cuda','--output',base)
    for i in range(v.world):call(py,'-B',HERE/'gate.py','--device',f'cuda:{i}','--output',dg/f'gpu{i}.json')
    limit=12 if arch=='olmoe' else 10
    call(py,'-B',p,'prepare','--architecture',arch,'--world',v.world,'--tokens',min(limit,2*v.world+4),'--layers',4,'--source','portable','--out',trace)
    call(*ep,p,'trace','--backend','nccl','--fixture',trace,'--cuda-gate',base,'--p6-device-gates',dg,'--candidate',*checks,'--out',f/'trace-check')
    call(py,'-B',p,'verify','--fixture',trace,'--out',f/'trace-check','--report',f/'complete_rank_gate.json','--eligible-report',rg)
    passed=[k for k in checks if not reservation or k in json.loads(rg.read_text())['cases']]
    if 'grouped_bf16' not in passed or 'rotated2' not in passed:raise RuntimeError('Grouped BF16 and ordinary must pass first')
    width=2048 if arch=='olmoe' else 1024
    rate_names={'p3_ordinary','shared32_p3_stateless','fit3_ordinary','shared32_fit3_single','fit4_ordinary','shared32_fit4_single'}
    rates=[k for k in passed if k in rate_names]
    allowed=set(rates)
    if rates:
        for ordinal in range(v.world):
            packet_check=f/f'recurrent-gpu{ordinal}.json'
            call(py,'-B',HERE/'recurrent_gate.py','--device',f'cuda:{ordinal}','--device-gate',dg/f'gpu{ordinal}.json',
                 '--rank-gate',rg,'--architecture',arch,'--candidate',*rates,'--output',packet_check)
            if reservation:
                r=json.loads(packet_check.read_text())
                assert r['width']==width and r['machine']['uuid']==str(props[ordinal].uuid)
                assert set(r['eligible'])|set(r['rejected'])==set(rates)
                allowed.intersection_update(r['eligible'])
        passed=[k for k in passed if k not in rate_names or k in allowed]
    if v.world==2:
        call(*ep,ROOT/'phase6/sideinfo/transport.py','nccl','--out',f/'fp8-dispatch.json')
        call(*ep,HERE/'fp8_joint.py','--backend','nccl','--width',width,7168,'--messages',1,128,512,
             '--warmup',5,'--reps',25,*(['--gates-only'] if v.gates_only else []),'--output',f/'fp8-joint.json')
    if v.checkpoint is not None:
        call(py,'-B',ROOT/'phase5/dist/checkpoint.py','--architecture',arch,'--checkpoint',v.checkpoint)
        if v.world==2:
            joint_args=['--quality-only'] if v.gates_only else ['--warmup',5,'--reps',max(12,v.reps)]
            if v.allow_fallback:joint_args.append('--allow-fallback')
            call(*ep,HERE/'live_joint.py','--backend','nccl','--model',arch,'--checkpoint',v.checkpoint,
                 '--documents',v.documents,'--joint-gate',f/'fp8-joint.json','--output',f/'fp8-joint-live.json',*joint_args)
            call(py,'-B',HERE/'live_joint_verify.py','--workload',v.documents,'--joint-gate',f/'fp8-joint.json',f/'fp8-joint-live.json')
        livecheck=f/'live-shadow'
        call(*ep,HERE/'live_shadow.py','live','--architecture',arch,'--backend','nccl','--checkpoint',v.checkpoint,'--documents',v.documents,
             '--prompt',8,'--batch-per-rank',1,'--generate',3,'--mode','quality','--out',livecheck,'--gate',rg,'--p6-device-gates',dg,'--candidate',*passed)
        call(py,'-B',HERE/'live_shadow.py','verify',livecheck,f/'eligible_live_shadow.json')
        if reservation:
            passed=json.loads((f/'eligible_live_shadow.json').read_text())['cases']
            if 'rotated2' not in passed:raise RuntimeError('Ordinary failed live numerical verification')
    if v.gates_only:return
    call(*ep,p,'link','--backend','nccl','--p6-device-gates',dg,'--gate',rg,'--width',2048 if arch=='olmoe' else 1024,'--output',f/'link')
    call(py,'-B',ROOT/'phase5/bench_cuda.py','--gate',base,'--width',width,'--messages',1,8,32,96,256,1024,4096,'--output',f/'base-kernels.json')
    rates=[k for k in passed if k in rate_names]
    if rates:
        call(py,'-B',HERE/'rate_bench.py','--run','--device-gate',dg/'gpu0.json','--rank-gate',rg,'--architectures',arch,
             '--candidate',*rates,'--messages',1,8,96,1024,4096,'--warmup',5,'--reps',25,'--tf32-probe','--output',f/'rate-kernels.json')
        if reservation:
            measured=json.loads((f/'rate-kernels.json').read_text())['results']
            assert len(measured)==1 and measured[0]['architecture']==arch
            good=set(measured[0]['eligible'])
            assert good|set(measured[0]['rejected'])==set(rates)
            passed=[k for k in passed if k not in rates or k in good]
    overlap_cases=[k for k in passed if k not in ('shared32_single_owner','shared32_plain','phase3_cr')]
    call(*ep,HERE/'overlap.py','--backend','nccl','--rank-gate',rg,'--device-gates',dg,'--candidate',*overlap_cases,'--width',width,'--output',f/'overlap.json')
    call(*ep,HERE/'overlap.py','--backend','nccl','--rank-gate',rg,'--device-gates',dg,'--candidate','grouped_bf16','--width',7168,'--output',f/'overlap-7168-bf16.json')
    for b in range(v.blocks):
        order=passed.copy();rng.shuffle(order)
        call(*ep,p,'trace','--backend','nccl','--fixture',trace,'--mode','bench','--cuda-gate',base,'--gate',rg,'--p6-device-gates',dg,'--warmup',5,'--reps',v.reps,'--candidate',*order,'--out',f/f'layer-{b}')
    if v.checkpoint is None:return
    for L,B,G in [(8,1,3),(32,2,8),(64,4,4)]:
        # Use a sufficiently long, frozen text manifest for each workload; checked identically for every arm.
        common=[*ep,p,'live','--architecture',arch,'--backend','nccl','--checkpoint',v.checkpoint,'--documents',v.documents,'--prompt',L,'--batch-per-rank',B,'--generate',G,
                '--gate',rg,'--p6-device-gates',dg]
        q=f/f'live-{L}-{B}-check';call(*common,'--mode','quality','--candidate',*passed,'--out',q)
        for b in range(v.blocks):
            order=passed.copy();rng.shuffle(order)
            call(*common,'--mode','bench','--quality-gate',q,'--warmup',5,'--reps',v.reps,'--candidate',*order,'--out',f/f'live-{L}-{B}-block{b}')
    if reservation:call(py,'-B',HERE/'summarize.py',f)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',action='store_true');p.add_argument('--allow-fallback',action='store_true');p.add_argument('--world',type=int,default=2)
    p.add_argument('--gates-only',action='store_true',help='Run packet, rank, FP8 and optional live-model correctness checks, then exit before performance measurements.')
    p.add_argument('--architecture',choices=['olmoe','granite'],default='olmoe');p.add_argument('--checkpoint',type=Path);p.add_argument('--documents',type=Path,default=HERE/'workloads.json')
    p.add_argument('--output',type=Path,required=True);p.add_argument('--blocks',type=int,default=5);p.add_argument('--reps',type=int,default=8);a=p.parse_args();a.output=a.output.resolve();run(a)

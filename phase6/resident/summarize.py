"""Derive paired engineering comparisons directly from the archived raw repetitions."""
import argparse,csv,hashlib,json
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;R=HERE/'results';OLD=HERE.parents[1]/'phase5'
def read(p):return json.loads(p.read_text())
def ci_ratio(x,y):
    x=np.array(x);y=np.array(y);samples=np.random.default_rng(662022).integers(len(x),size=(10000,len(x)))
    stat=np.median(x[samples],1)/np.median(y[samples],1)
    return (np.median(x)/np.median(y),*np.percentile(stat,[2.5,97.5]))
def fmt(x,d=1):return f'{x:,.{d}f}'
def txt_ratio(r):return f'{r[0]:.2f} [{r[1]:.2f}, {r[2]:.2f}]'
def writecsv(p,rows):
    with p.open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def tbl(header,rows):return '\n'.join(['| '+' | '.join(header)+' |','|'+'|'.join(['---']*len(header))+'|',*['| '+' | '.join(str(x) for x in r)+' |' for r in rows]])
def micro():
    rows=[];comp=[];display=[]
    for model in ('granite','olmoe'):
        for n in (8,96,1024,4096):
            for backend in ('mps','native'):
                dat=read(R/f'{backend}-{model}-{n:04}.json');names=list(dat['paths'])
                ordinary=next(x for x in names if x.startswith('rotated2'))
                p=dat['paths'];ref=p[ordinary]['device_us']['raw']
                for name,obj in p.items():
                    gpu=obj['device_us'];ratio=ci_ratio(gpu['raw'],ref)
                    assert len(gpu['raw'])==25 and gpu['p50']==np.median(gpu['raw'])
                    rows.append(dict(backend=backend,model=model,messages=n,arm=name,median_gpu_us=gpu['p50'],p95_gpu_us=gpu['p95'],
                                     median_sync_host_us=obj['sync_host_us']['p50'],ratio=ratio[0],lower=ratio[1],upper=ratio[2]))
                if backend=='mps':
                    paths=['grouped_bf16/same','rotated2/same',*['shared32_single/'+m for m in ('same','rank','gemm_rank')]]
                    display.append([model,n,*[fmt(p[s]['device_us']['p50']) for s in paths],txt_ratio(ci_ratio(p[paths[-1]]['device_us']['raw'],ref))])
                    for name,obj in dat['stages'].items():
                        comp.append(dict(model=model,messages=n,stage=name,gpu_p50_us=obj['device_us']['p50'],gpu_p95_us=obj['device_us']['p95'],
                                         sync_host_p50_us=obj['sync_host_us']['p50']))
    writecsv(R/'kernel_summary.csv',rows);writecsv(R/'stage_summary.csv',comp)
    a=read(R/'attribution.json');attrs=[]
    for m,v in a['models'].items():
        for stage,d in v['timings'].items():attrs.append([m,stage,fmt(d['host_us']['p50']),fmt(d['device_us']['p50']) if d['device_us'] else '—'])
    body=['# GPU work and persistent resources',
          '[E] The two endpoints operate on distinct input and parameter buffers. The ordinary and predictive paths consume identical captured message sets. All kernel medians below use completed M4 GPU command-buffer intervals, in microseconds, on the PyTorch MPS stream. Five warmups precede 25 randomly interleaved measurements per arm. The last column is the ratio of median device times, with a paired repeat-bootstrap interval. GPU clocks and concurrent CPU quality jobs can change absolute values. The ratio uses its own interleaved ordinary comparator.',
          tbl(['Model','Active returns','Grouped BF16','Rotated ordinary','Direct frozen predictor','Rank-summed owner','Batched GEMM + rank','GEMM/ordinary [95%]'],display),
          '[E] The same-burst ratio for the fastest predictive variant remained above 2× at both large sizes on both architectures. Rank-space expansion helped, and the batched FP32 projection reduced computation time further. The results fail the requested 1.5× feasibility threshold on this device. A dedicated native command-queue control independently times frozen versus rank-summed arithmetic without the Torch dispatch interface. [All comparisons, p95 and host times](kernel_summary.csv) · [Stage observations](stage_summary.csv)',
          '## Latency attribution',
          '[F] The stage CSV measures input casts, sender and owner projections, per-message latent mixing, sender expansion and bias, fused packing/q8 maintenance, owner latent reduction and receiver reconstruction. Stage timings isolate kernels and include launch costs, so they do not add up to a fused-path time. The sealed Phase 5 diagnostics separately materialize subtraction, history application, scale fitting and code reassignment, packing, local reconstruction, q8 storage and prediction addition. These arithmetic routines are unchanged in the direct encoder. [Original isolated codec stages](../../../phase5/results/stages)',
          tbl(['Model','Controlled operation','Host p50 µs','Device p50 µs'],attrs),
          '[F] The installation probe copies one entire layer of BF16 parameters into an existing MPS buffer. The GPU-to-GPU copy uses equal bytes and preallocated endpoints. The scan reads each parameter once and writes one partial sum per 32 coordinates. Logical reads may hit cache. The allocation control exercises the warmed PyTorch pool without GPU work. The empty synchronization control includes timer-call overhead. Changing q8 scales and bank values to zero in the same storage demonstrates forward reset and reuse. Other raw observations time construction of each workspace. The GPU timer retains the actual native command buffers at the boundaries of each MPS-stream region and uses GPUStartTime and GPUEndTime after synchronization. A region with several command buffers can include device scheduling gaps. [Attribution and alias probe](attribution.json) · [Timer](../timer.mm)',
          '[D] Per width d, rank r, m remote groups, t tokens, and k selected remote expert slots, the original two-endpoint schedule uses (m+t)dr input MACs, 2kr² mixing MACs, 2mdr expansion MACs and the gated expert intercept terms. One expansion per home token changes 2mdr to (m+t)dr when all participating tokens have remote returns. The reduction costs up to mr additions, and each active bias must still be applied. The benchmark charges its t allocated rows, including any local-only rows. In the GEMM path, physical BF16 U and V are also cached as FP32 and MPS inputs are converted using shared reusable FP32 workspace. The prototype allocates common diagnostic buffers, including a full owner output scratch even in rank-only mode. The allocation observations report the implemented capacity.',
          '[H] Batched accelerators and production group/pack fusion could change these costs on NVIDIA. The measured sender quantization/q8 update, casts, bias addition and receiver combination remain on the dependency path. Eliminating a host transfer alone is insufficient to establish a deployment advantage.']
    (R/'KERNELS.md').write_text('\n\n'.join(body)+'\n')
def live():
    data=read(R/'run.json');assert data['passed'] and data['layers']==24
    fields=['document','arm','gpu_model','ttft_p50_ms','ttft_p95_ms','itl_p50_ms','itl_p95_ms','p50_ms','p95_ms','prompt_tokens_s','incremental_decode_tokens_s','tokens_s','ratio_grouped','ratio_grouped_lo','ratio_grouped_hi']
    timing=[];display=[];compar=[]
    for test in data['timing']:
        s=test['samples'];control=np.array([r['request_ms'] for r in s['grouped_bf16/same']])
        for arm,rs in s.items():
            assert len(rs)==test['repeats'] and all(len(q['generated'])==3 for q in rs)
            tt=[r['step_ms'][0] for r in rs];itl=np.array([r['step_ms'][1:] for r in rs]).ravel()
            elapsed=np.array([r['request_ms'] for r in rs]);med=np.median(elapsed);ratio=ci_ratio(elapsed,control)
            record=dict(zip(fields,[test['document'],arm,'Apple M4',np.median(tt),np.percentile(tt,95),np.median(itl),np.percentile(itl,95),med,np.percentile(elapsed,95),12000/np.median(tt),1000/np.median(itl),3e3/med,*ratio]));timing.append(record)
            display.append([test['document'],arm,*[fmt(record[k]) for k in ('ttft_p50_ms','itl_p50_ms','p50_ms','p95_ms')],txt_ratio(ratio)])
        for left,right in [('shared32_single/weights_only','shared32_single/staged'),('shared32_single/same','shared32_single/weights_only'),
                           ('shared32_single/rank','shared32_single/same'),('shared32_single/gemm_rank','shared32_single/same'),('rotated2/same','grouped_bf16/same')]:
            compar.append([test['document'],left,right,txt_ratio(ci_ratio([v['request_ms'] for v in s[left]],[v['request_ms'] for v in s[right]]))])
    writecsv(R/'serving.csv',timing)
    dev=[];quality=[]
    for name in ('shared32_single/rank','shared32_single/gemm_rank'):
        scores=[d['scores'][name] for d in data['quality']];orig=[d['scores']['shared32_single/same'] for d in data['quality']]
        n=np.array([s['n'] for s in scores]);diff=np.array([a['nll_sum']-b['nll_sum'] for a,b in zip(scores,orig)])
        draw=np.random.default_rng(662025).integers(len(n),size=(20000,len(n)));delta=diff.sum()/n.sum();upper=np.percentile(diff[draw].sum(1)/n[draw].sum(1),95)
        logits=sum(s['logits'] for s in scores);rmse=(sum(s['logit_sse'] for s in scores)/logits)**.5
        changed=sum(s['changes'] for s in scores)/sum(s['route_n'] for s in scores)
        greedy=sum(sum(x==y for x,y in zip(a['greedy'],b['greedy'])) for a,b in zip(scores[:2],orig[:2]))
        dev.append([name,int(n.sum()),f'{delta:+.6f}',f'{upper:+.6f}','passes' if upper<.01 else 'unresolved',f'{rmse:.5f}',f'{100*changed:.3f}%',f'{greedy}/6'])
    docs=data['quality'][:2]
    for doc in docs:
        for k,r in doc['scores'].items():
            quality.append([doc['document'],k,fmt(r['nll_sum']/r['n'],4),fmt((r['logit_sse']/r['logits'])**.5,4),r['changes'],r['prefill_return_B'],sum(n for key,n in r['copies'].items() if key=='host_to_Metal_shared_buffer')])
    copies=[]
    for doc in docs:
        for arm in ('grouped_bf16/staged','rotated2/staged','shared32_single/staged','shared32_single/weights_only','shared32_single/same'):
            v=doc['scores'][arm]['copies']
            bulk=sum(x for k,x in v.items() if k.startswith('MPS_to_host'))
            copies.append([doc['document'],arm,*[fmt(x/2**20,2) for x in (bulk,v.get('host_to_Metal_shared_buffer',0),v.get('Metal_shared_buffer_to_host',0),v.get('host_to_MPS_combined_outputs',0))]])
    body=['# Full-model Granite GPU observation','[E] Each timed request executes the complete pinned 24-layer Granite model and its autoregressive KV cache on one Apple M4. The two development prompts each have 12 input tokens and three generated tokens. Three warmups and nine interleaved repetitions are used per arm per prompt. Native Torch uses its usual MoE combine. All other arms use the same grouped-BF16 remote/local protocol. Rotated ordinary and every predictive arm emit 400-byte return records. Active counts and conditioning can differ by method. Ratios use the direct grouped BF16 request on each prompt. The intervals resample nine interleaved repetitions and describe run variability on these workloads. This study contains no physical network.',
          tbl(['Prompt','Path','TTFT p50 ms','ITL p50 ms','Request p50 ms','p95 ms','Request/grouped [95%]'],display),
          '## Controlled placement and arithmetic comparisons',tbl(['Prompt','Numerator','Denominator','Latency ratio [95%]'],compar),
          '[F] Staged mode runs the Phase 5 return path with CPU-side weights preloaded equally for all staged treatments. Weights-only mode keeps the two independent parameter replicas in their original custom Metal storage. Direct mode uses GPU-resident route plans, inputs, outputs, histories and reusable buffers. Rank mode then changes the owner expansion order; GEMM additionally uses batched FP32 input and sender-output projection. Direct and staged implementations use different plan shapes and queues, so their residual difference includes both orchestration and layout. The synchronized host intervals include the native router’s per-expert segment-count readback. Timed direct paths do no explicit CPU readback of codec data.',
          '## Explicit codec data staging',
          tbl(['Prompt','Method','MPS → host MiB','Host → Metal MiB','Metal → host MiB','Host → MPS MiB'],copies),
          '[F] Both endpoints have permanent predictor installations in direct mode. The device still copies BF16 dispatch hidden vectors and sparse IDs/gates locally for sender-only access. All implementations also execute 24 native expert-count readbacks per model forward, for 18 KiB of logical count values across these three-token requests. These staging counters describe program transfers. Physical DRAM traffic and physical link bytes remain unmeasured.',
          '## Development arithmetic check',tbl(['Candidate','Targets','ΔNLL vs direct','One-sided upper 95%','0.01 screen','Logit RMSE','Route change','Matched greedy tokens'],dev),
          '[F] Each forward has separate evolving routes and newly zeroed history. The first two rows for the score aggregation use the short timing prompts; the other ten use up to 48 paired targets from each reused development document. Intervals resample documents with common draws and weight scored positions. The longer examples compare against the direct frozen-arithmetic implementation. For the short prompts, raw logit/route differences use the original staged codec. The documented direct/staged equality determines when those logit comparisons coincide. Reused development data provide an engineering check.',
          tbl(['Prompt','Path','NLL','RMSE vs own original','Changed top-8','Prefill return B','Staged host → Metal B per request'],quality),
          '[F] The reported allocations include all simultaneously constructed diagnostic variants and both custom and Torch buffers. They are lower-bound snapshots of this harness and do not isolate deployed peak memory. [Raw repetitions, diagnostics, prompts and hashes](run.json) · [Latency and throughput](serving.csv)']
    (R/'SERVING.md').write_text('\n\n'.join(body)+'\n')
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('section',choices=('micro','live','all'));a=ap.parse_args()
    if a.section in ('all','micro'):micro()
    if a.section in ('all','live'):live()

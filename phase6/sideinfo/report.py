"""Derive cross-arm comparisons directly from the exploratory article records."""
from collections import defaultdict
from pathlib import Path
import argparse
import math
import numpy as np
from shared import HERE,OUT,P4,read,write,filehash
from live_api import documents
from layer import ARMS
from granite import NAMES
LABEL={'native':'Native BF16','bf16_grouped':'BF16 / grouped BF16','bf16_rotated':'BF16 / rotated ordinary 2-bit',
       'bf16_fitted':'BF16 / fitted ordinary 2-bit','bf16_cr':'BF16 / fitted CR 2-bit',
       'bf16_shared32_plain':'BF16 / fitted shared32 stateless','bf16_shared32_single':'BF16 / predictive single',
       'fp8_grouped':'FP8 / grouped BF16','fp8_fp8':'FP8 / block FP8','fp8_rotated':'FP8 / rotated ordinary 2-bit',
       'fp8_cr':'FP8 / fitted CR 2-bit','fp8_shared32_single':'FP8 / predictive single, matched',
       'fp8_original_home':'FP8 / predictive single, original BF16 home','bf16_home_bf16_products':'BF16 / BF16 products at owner',
       'bf16_both_bf16_products':'BF16 / BF16 products at both ends','bf16_home_reverse':'BF16 / reverse-order owner',
       'bf16_home_injected':'BF16 / owner +10% RMS intervention','bf16_route':'Gate + local expert ID',
       'bf16_paid':'Gate + eight transmitted router features','bf16_oracle':'Gate + all router logits (oracle)'}

def md(head,rows):
    return '\n'.join(['| '+' | '.join(head)+' |','|'+'|'.join('---' for _ in head)+'|',*['| '+' | '.join(map(str,r))+' |' for r in rows]])
def bound(x):return f"{x['point']:+.4f} [{x['low']:+.4f}, {x['high']:+.4f}]"
def aggregate(model):
    base='dev-' if model=='olmoe' else 'granite-dev-'
    raw=defaultdict(list);names=[a.name for a in ARMS] if model=='olmoe' else list(NAMES)
    depth={}
    for i in range(3):
        doc=read(OUT/f'{base}{i}.json')
        assert set(doc['rows'])==set(names)
        for k,x in doc['rows'].items():
            raw[k].extend(x['items'])
            if k not in ('fp8_original_home','bf16_home_bf16_products','bf16_home_reverse','bf16_home_injected','bf16_both_bf16_products'):continue
            groups=np.array([[sum(l[f]) for f in ('mismatch_sse','quantization_sse')] for l in x['layers']]).reshape(4,-1,2).sum(1)
            depth[k]=depth.get(k,0)+groups
    d=documents();assert all([r['id'] for r in rr]==[x['id'] for x in d] for rr in raw.values())
    B=np.random.default_rng(63107).integers(0,12,(16000,12));data={};absrec={}
    def estimates(x):return dict(point=float(x[0]),low=float(np.quantile(x[1:],.025)),high=float(np.quantile(x[1:],.975)))
    for k,rs in raw.items():
        v=lambda key:np.array([r[key] for r in rs],dtype=np.float64)
        def ratio(a,b):
            aa=v(a);bb=v(b);return np.r_[aa.sum()/bb.sum(),aa[B].sum(1)/bb[B].sum(1)]
        z=dict(nll=ratio('nll_sum','tokens'),acc=ratio('correct','tokens'),logit_rmse=np.sqrt(ratio('logit_sse','nlogits')),
               changes=ratio('route_changed','routes'))
        z['ppl']=np.exp(z['nll'])
        data[k]=z;tot=lambda key:v(key).sum()
        absrec[k]={'metrics':{f:estimates(arr) for f,arr in z.items()},'targets':int(tot('tokens')),'messages':int(tot('messages')),
         'dispatch_bytes':int(tot('dispatch_bytes')),'return_bytes':int(tot('return_bytes')),
         'dispatch_B_per_target':tot('dispatch_bytes')/tot('tokens'),'return_B_per_target':tot('return_bytes')/tot('tokens'),
         'total_B_per_target':(tot('return_bytes')+tot('dispatch_bytes'))/tot('tokens'),
         'mismatch_rel_rms_to_quant':float(np.sqrt(tot('mismatch_sse')/tot('quantization_sse'))) if tot('quantization_sse')>0 else None,
         'mismatch_rel_rms_to_pred':float(np.sqrt(tot('mismatch_sse')/tot('prediction_signal_sse'))) if tot('prediction_signal_sse')>0 else None,
         'relative_return_sse':tot('return_error_sse')/tot('signal_sse') if tot('signal_sse')>0 else None}
    comparisons={k:{j:{f:estimates(data[k][f]-data[j][f]) for f in ('nll','acc','changes','logit_rmse')} for j in names if j!=k} for k in names}
    return dict(absolute=absrec,paired=comparisons,mismatch_over_quant_by_depth_quarter={k:np.sqrt(v[:,0]/v[:,1]).tolist() for k,v in depth.items()},
                seed=63107,draws=16000,raw_sources={f'{base}{i}.json':filehash(OUT/f'{base}{i}.json') for i in range(3)})

def main():
    sections=['# FP8 dispatch, endpoint mismatch and router side information',
       '[F] These are development diagnostics. OLMoE used twelve disjoint-from-fit development windows, 64 tokens per article. The Granite transfer used the same twelve texts retokenized with its own tokenizer and capped at 64 tokens. Each experiment used eight virtual expert ranks on one M4 CPU. Article-level paired 95% intervals use 16,000 bootstrap draws without multiplicity correction. The upper 2% BF16 margin decision belongs to the separate frozen confirmation. [Protocol and prespecified candidates](PROTOCOL.md)']
    both={}
    for m in ['olmoe','granite']:
        if not (OUT/('dev-2.json' if m=='olmoe' else 'granite-dev-2.json')).exists():continue
        v=aggregate(m);both[m]=v;absrec=v['absolute'];names=list(absrec)
        row=[]
        for k,z in absrec.items():
            met=z['metrics'];pred=lambda f:met[f]['point']
            row.append([LABEL[k],f"{pred('ppl'):.3f}",f"{100*pred('acc'):.2f}%",f"{pred('logit_rmse'):.3f}",f"{100*pred('changes'):.2f}%",
                *[f"{z[f]/1024:.1f}" if k!='native' else '—' for f in ('dispatch_B_per_target','return_B_per_target','total_B_per_target')]])
        sections+=['## '+('OLMoE' if m=='olmoe' else 'Granite')+' full-model development',
            f"[E] All {len(absrec)} paths and {absrec['native']['targets']:,} next-token targets are included. Costs sum actual serialized application records over observed routes, including metadata. Transport alignment and count exchanges would depend on the physical collective. The oracle consumes additional untransmitted features and has no deployable byte budget.",
            md(['Path','PPL','Top-1','Logit RMSE','Changed routes','Dispatch KiB/target','Return KiB/target','Total KiB/target'],
               [[*e[:5],'oracle','oracle','oracle'] if 'oracle' in e[0] else e for e in row])]
        pairs=[('fp8_grouped','bf16_grouped'),('fp8_rotated','bf16_rotated'),('fp8_cr','bf16_cr'),
               ('fp8_shared32_single','bf16_shared32_single'),('fp8_shared32_single','fp8_rotated'),('fp8_original_home','fp8_shared32_single'),
               ('fp8_fp8','fp8_grouped'),('fp8_fp8','bf16_shared32_single'),('fp8_shared32_single','fp8_fp8'),('bf16_home_bf16_products','bf16_shared32_single'),('bf16_both_bf16_products','bf16_shared32_single'),
               ('bf16_home_reverse','bf16_shared32_single'),('bf16_home_injected','bf16_shared32_single'),
               ('bf16_route','bf16_shared32_plain'),('bf16_paid','bf16_route'),('bf16_oracle','bf16_paid')]
        sections+=[md(['Left','Reference','ΔNLL [paired 95%]','Endpoint RMS / quantization RMS, left'],
                 [[LABEL[a],LABEL[b],bound(v['paired'][a][b]['nll']),f"{absrec[a]['mismatch_rel_rms_to_quant']:.4f}" if absrec[a]['mismatch_rel_rms_to_quant'] is not None else '—']
                  for a,b in pairs if a in names and b in names])]
        comp=v['paired']
        base=absrec['bf16_shared32_single'];f8=absrec['fp8_fp8'];low=absrec['fp8_shared32_single']
        saved=100*(1-f8['total_B_per_target']/base['total_B_per_target'])
        sections+=[f"[E] Joint FP8 dispatch and returns used {saved:.1f}% fewer serialized bytes per target than BF16 dispatch with predictive single-history. Its ΔNLL was {bound(comp['fp8_fp8']['bf16_shared32_single']['nll'])} nat/token. With FP8 dispatch held constant, using predictive two-bit returns saved another {100*(1-low['total_B_per_target']/f8['total_B_per_target']):.1f}% of the FP8/FP8 bytes and changed NLL by {bound(comp['fp8_shared32_single']['fp8_fp8']['nll'])}. This comparison prices both legs; routing changes are reflected in the counts."]
        if m=='olmoe':
            sections+=["[F] The initial development protocol specified a 64-ID window. The scorer capped archived spans at 64; all 12 supplied OLMoE development spans have 48 tokens. This gives 564 targets (12 × 47). All reported losses and paired intervals use the actual article lengths. The fresh study has its own 64-token inputs. [Original development spans](../../phase4/results/dev.json)"]
            sections+=["[E] Paid router features improved the local gate predictor’s point PPL. The paired development interval for the incremental gain includes zero. The all-logit oracle had worse NLL than the paid predictor despite lower fixed-trace reconstruction SSE; it is an information relaxation, with no guarantee that its fitted MSE estimator minimizes NLL. The controlled 10%-RMS owner disturbance hurt NLL. The other arithmetic perturbations had smaller endpoint RMS and inconclusive loss comparisons. A small matched-data panel cannot validate endpoint mismatch as a serving optimization."]
        q=v['mismatch_over_quant_by_depth_quarter']
        sections+=['[E] Exploratory depth breakdown. Each cell divides the RMS sender–owner mismatch by RMS quantization innovation on the same candidate trajectory and depth quartile. A relatively large early mismatch can be obscured in the whole-model energy ratio. These diagnostics cannot attribute a downstream route change to a particular layer.',
                   md(['Owner arithmetic','First quarter','Second','Third','Final quarter'],[[LABEL[k],*[f'{x:.3g}' for x in row]] for k,row in q.items()])]
    data=read(OUT/'fixed.json');obs={}
    for k,ls in data['observations'].items():
        t=lambda key:sum(sum(l[key]) for l in ls)
        obs[k]=dict(messages=int(t('messages')),error_over_signal=t('error_sse')/t('signal_sse'),residual_over_signal=t('residual_sse')/t('signal_sse'),
           mean_relative_error=t('per_message_relative_sse')/t('messages'),dispatch_bytes=int(t('dispatch_bytes')))
    sections+=['## Fixed-trajectory attribution',
       '[E] On the same captured grouped-BF16 expert returns, all router predictors lowered aggregate reconstruction error relative to ordinary fitted coding. All three also raised the mean per-message relative error. This gives extra weight to low-energy messages. Of these five configurations, frozen shared32 had the lowest aggregate error. The paid latent adds 16 bytes per destination on every active remote token. Additional-logit oracle traffic is uncharged and nondeployable.',
       md(['Source','Messages','Residual/source energy','Reconstruction SSE/source','Mean per-message relative SSE','Dispatch MiB'],[
           [LABEL[k],f"{z['messages']:,}",f"{z['residual_over_signal']:.4f}",f"{z['error_over_signal']:.4f}",f"{z['mean_relative_error']:.4f}",f"{z['dispatch_bytes']/2**20:.2f}" if k!='bf16_oracle' else 'oracle'] for k,z in obs.items()])]
    from safetensors.torch import load_file
    from prediction_api import weights
    static={k:0 for k in ('route','paid','oracle','shared32')}
    archive_bytes=0
    for l in range(16):
        w=load_file(str(HERE/'weights'/f'{l:02}.safetensors'))
        archive_bytes+=sum(v.nbytes for v in w.values())
        for k in ('route','paid','oracle'):
            keys=['mean','basis',k+'_coef',k+'_bias']+(['center','proj'] if k=='paid' else [])
            static[k]+=sum(w[j].nbytes for j in keys)
        static['shared32']+=sum(v.nbytes for v in weights('shared32',l).values() if hasattr(v,'nbytes'))
    sections+=['## Predictor storage and arithmetic',
        '[D] Required BF16 predictor tensors per complete OLMoE endpoint replica are listed below. The current reference loader caching all three router variants loads '+f'{archive_bytes/2**20:.2f} MiB of tensor data. FP32 working copies and dispatch records add memory. Each routing-feature expansion costs approximately M×8×2,048 MACs per endpoint for M returned groups. Per expert slot add 8×F coefficient MACs (F=1, 9 or 65) and the gate-weighted latent and full-width bias. Paid features add 64×8 PCA MACs per participating token at the home. Original shared32 uses a 2,048×32 input projection as well as its 32×2,048 expansion.',
        md(['Representation','Required bytes per replica','MiB over eight replicas','Extra dispatch B/return'],[
            [k, f"{size:,}",f"{8*size/2**20:.2f}",'16' if k=='paid' else ('oracle' if k=='oracle' else '0')] for k,size in static.items()])]
    tim=read(OUT/'timing.json')['records'];timrows=[]
    for record in tim:
        for k,val in record['quantiles_us'].items():timrows.append([record['messages'],k,f'{val[0]:.1f}',f'{val[1]:.1f}'])
    sections+=['## CPU overhead attribution',
       '[E] A single CPU thread measured the block-FP8 pack, independent sender unpack, owner reconstruction, paid feature projection and two separate endpoint predictors on layer-5 development inputs. Each cell has three warmups and twelve interleaved repetitions with a seeded randomized order. Host load varies. Owner FP8 encode/decode here reuses one reconstruction per participating home token, while the parity-instrumented model runner recomputes per active sender bucket. The oracle prediction timing excludes sending its full router logits. [Raw component timings](results/timing.json)',
       md(['Returns','Measured component','Median µs','p95 µs'],timrows)]
    mid=next(r['quantiles_us'] for r in tim if r['messages']==96)
    sections+=[f"[E] At 96 captured returns the two endpoint predictors using local IDs and gates took {mid['bf16_route_two_predictions'][0]/1000:.2f} ms on one CPU thread. Shared32 took {mid['bf16_shared32_two_predictions'][0]/1000:.2f} ms. Their required BF16 parameter replicas occupy {static['route']/2**20:.2f} and {static['shared32']/2**20:.2f} MiB. The unaugmented route predictor warrants a matched future check if predictor installation or cost is binding. Its development loss interval against stateless shared32 includes zero, and paying 16 bytes per remote destination for router features has no established incremental quality benefit. None of these three candidates was promoted to the frozen high-rate study."]
    genpath=OUT/'greedy.json'
    if genpath.exists():
        g=read(genpath)['generations'];key='bf16_shared32_single'
        def matches(k,ref):return sum(np.equal(g[k],g[ref]).flatten())
        def pref(k,ref):
            return [next((i for i,(x,y) in enumerate(zip(a,b)) if x!=y),len(a)) for a,b in zip(g[k],g[ref])]
        sections+=['## Greedy stability','[E] Two OLMoE development prefixes of 24 tokens each generated four tokens. Each path fed back its own greedy choice. These diagnostics show changes to individual trajectories. Their sample size cannot establish population-level equivalence.',
            md(['Path','Matched native /8','Matched BF16 predictive single /8','Common prefix vs BF16 predictive per prompt'],
               [[LABEL[k],matches(k,'native'),matches(k,key),str(pref(k,key))] for k in g]),
            f"[E] Changing only the FP8 predictive owner from a reconstructed dispatch to the original BF16 activation gave {matches('fp8_original_home','fp8_shared32_single')}/8 matched token positions versus the consistent-input FP8 predictor. The two common-prefix lengths were {pref('fp8_original_home','fp8_shared32_single')}. Relative to BF16 predictive single, reversing the owner’s FP32 reduction order matched {matches('bf16_home_reverse',key)}/8 positions despite its very small immediate endpoint mismatch. These sequences illustrate sensitivity of greedy decoding."]
    if (OUT/'granite-greedy.json').exists():
        g=read(OUT/'granite-greedy.json')['generations']
        rows=[]
        for k,seq in g.items():
            matches=[int(np.equal(seq,g[ref]).sum()) for ref in ('native','bf16_shared32_single','fp8_shared32_single')]
            rows.append([LABEL[k],*matches])
        sections+=['### Granite transfer',
            '[E] Two 24-token development prefixes were retokenized for Granite. Each path generated its own four greedy tokens per prompt, resetting the ledger before each full-prefix forward. The entries count exact token matches across the eight positions. [Full Granite sequences](results/granite-greedy.json)',
            md(['Path','Matched native /8','Matched BF16 predictive /8','Matched FP8 predictive /8'],rows)]
    sections+=['## Numerical and information contract',
       '[F] For a group of 128 hidden channels, the FP8 format sends E4M3FN values and one FP16 absmax/448 scale. The encoder rounds the scale before assigning nearest FP8 codes and saturates at ±448. Zero blocks use unit scale. Each packed dispatch record has a 16-byte header, one uint8 expert ID and one BF16 gate for each local expert slot, and optional BF16 router features. Each active sender receives its own record. The home rank retains the original input for local experts. Remote expert MLPs use the activation decoded from their records. Local compensation state is indexed by token and sender, and a new state is created for every independent forward. [Sender protocol](protocol.py) · [Live layer](layer.py)',
       '[D] With source y, predicted sender and receiver values pₛ,pᵣ, feedback f and u=y−pₛ+f, the reconstructed output minus the unquantized contribution is (Q(u)−u)+f+(pᵣ−pₛ). Endpoint disagreement adds directly at that layer. Its RMS relative to quantization innovation above is measured on each candidate’s actual route trajectory. End-to-end NLL can respond nonlinearly to route changes.',
       '[F] The router-only model receives each sender’s selected local IDs and gates. One shared rank-eight output basis is reused from the historical fit. The paid model receives an additional eight BF16 PCA coordinates of all router logits. The oracle is granted full logits at both endpoints, outside the dispatch protocol. Predictions include the expert-specific conditional mean, gate weighting and a rank-eight response to the gate or other features. Per-expert intercepts, ridge weights, output basis and paid PCA factors all count toward static storage. A sender cannot reconstruct untransmitted full router logits using its received local IDs and gates alone.',
       '[F] The full-model tests use real serialized arrays with independent decoders in one process. A separate two-process Gloo check transported the block-FP8 records over loopback with reordered and empty splits and checked the received activation, gates, expert IDs and packet digests. The same portable gate accepts NCCL on two NVIDIA devices. [Independent Gloo packet checks](results/transport-gloo.json) They measure logical application bytes and actual reference arithmetic. CPU measurements, simulated placement and program allocation under this adapter do not establish GPU-kernel speed or physical-network savings. [Rescoring and audit](verify.py) · [Independent fit](routefit.py) · [Development records](results)']
    write(OUT/'summary.json',dict(by_model=both,fixed=obs,predictor_replica_bytes=static))
    (HERE/'REPORT.md').write_text('\n\n'.join(sections)+'\n')
if __name__=='__main__':main()

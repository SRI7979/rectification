"""Paired estimates and joint test for the fixed 48–article post-development FP8 audit."""
import math
import numpy as np
import mpmath as mp
from secondary import DEST,NAMES,SOURCE,design
from shared import HERE,read,filehash,write
from report import md,LABEL

def t975(n):
    df=n-1;t=mp.findroot(lambda x:.5*mp.betainc(df/2,.5,0,df/(df+x*x),regularized=True)-.025,2.0)
    return float(t)
def main():
    freeze=read(DEST/'freeze.json');assert freeze==design()
    digest=filehash(DEST/'freeze.json');docs=read(SOURCE)['items'][:48];rows={k:[] for k in NAMES}
    for i in range(6):
        r=read(DEST/f'batch{i}.json');assert set(r['arms'])==set(NAMES) and digest==r['freeze']
        for k,items in r['arms'].items():
            assert [(r['id'],r['cluster']) for r in items]==[(d['id'],d['cluster']) for d in docs[i*8:i*8+8]]
            for it in items:
                assert it['nlogits']==63*50304 and it['routes']==64*16 and it['tokens']==63 and it['mismatch_sse']==0
                if k=='native':assert not it['messages'] and not it['return_bytes']
                else:
                    bytesreturn={'bf16_grouped':4112,'bf16_shared32_single':784,'fp8_fp8':2096,'fp8_shared32_single':784}[k]
                    assert it['return_bytes']==it['messages']*bytesreturn
                    slot3=it['dispatch_bytes']-it['messages']*(4112 if k.startswith('bf16_') else 2096)
                    assert slot3%3==0 and it['messages']<=slot3//3<=it['messages']*8
            rows[k]+=items
    indices=np.random.default_rng(63148).integers(0,48,size=(16000,48));upper=t975(48)
    data={};stats={}
    for k,ls in rows.items():
        A=lambda field:np.array([z[field] for z in ls],np.float64)
        metrics=dict(nll=A('nll_sum')/63,accuracy=A('correct')/63,rmse2=A('logit_sse')/(63*50304),
            routing=A('route_changed')/(64*16),dispatch=A('dispatch_bytes')/63,returns=A('return_bytes')/63)
        metrics['total']=metrics['dispatch']+metrics['returns'];data[k]=metrics
        st={f:float(a.mean()) for f,a in metrics.items()};st['ppl']=math.exp(st['nll']);st['logit_rmse']=math.sqrt(st['rmse2'])
        stats[k]=st
    pairs={}
    for name,vec in data.items():
        pairs[name]={}
        for ref,orig in data.items():
            if name==ref:continue
            d={}
            for field in ('nll','accuracy','routing','dispatch','returns','total'):
                delta=vec[field]-orig[field];m=float(delta.mean());se=float(delta.std(ddof=1)/math.sqrt(len(delta)))
                bs=np.quantile(delta[indices].mean(1),[.025,.975]).tolist()
                d[field]=dict(mean=m,upper_975=m+upper*se,paired95_bootstrap=bs)
            pairs[name][ref]=d
    chosen=pairs['fp8_fp8']['bf16_shared32_single'];native=pairs['fp8_fp8']['native']['nll']
    joint=chosen['nll']['upper_975']<0 and chosen['total']['upper_975']<0
    lower=pairs['fp8_shared32_single']['fp8_fp8']
    results=dict(arms=stats,paired=pairs,primary_secondary_joint_pass=joint,df=47,student_975=upper,raw_n_articles=48,
        fresh_targets=3024,freeze=digest,report_source=filehash(HERE/'secondary_report.py'),scope='Prospective OLMoE secondary motivated by development, shares first 48 documents with high-rate confirmation.')
    write(DEST/'summary.json',results)
    name=lambda k:LABEL[k]
    lines=['# Joint FP8 precision on 48 fresh OLMoE articles',
           '[F] This secondary audit was frozen after an initial development observation and before reading fresh scores. It uses the first 48 articles in the Phase 6 OLMoE confirmation manifest. The high-rate primary and this audit share inputs, and are statistically dependent. Each layer used actual serialized dispatch and return buffers, CPU expert computation on decoded activations and independently reset per-forward histories. There were 3,024 next-token targets. [Prespecified analysis](FRESH.md) · [Freeze and input hashes](results/secondary/freeze.json)',
           md(['Path','PPL','Top-1','Logit RMSE','Routing change','Dispatch KiB/target','Return KiB/target','Total KiB/target'],[
               [name(k),f"{z['ppl']:.3f}",f"{z['accuracy']*100:.2f}%",f"{z['logit_rmse']:.3f}",f"{z['routing']*100:.2f}%",
               *[f"{z[f]/1024:.2f}" if k!='native' else '—' for f in ('dispatch','returns','total')]] for k,z in stats.items()]),
           '[E] The designated joint test '+('passed' if joint else 'did not pass')+'. For FP8/FP8 minus BF16-dispatch predictive 2-bit, the table gives paired mean differences and upper one-sided 97.5% t bounds. The rule requires both upper bounds below zero.',
           md(['Metric','Difference','Upper 97.5%','Paired bootstrap 95%'],[
               [label,f"{chosen[f]['mean']/den:+.5f}",f"{chosen[f]['upper_975']/den:+.5f}",str([round(x/den,5) for x in chosen[f]['paired95_bootstrap']])] for f,label,den in
               [('nll','NLL (nat/target)',1),('dispatch','Dispatch (KiB/target)',1024),('returns','Return (KiB/target)',1024),('total','Both legs (KiB/target)',1024)]]),
           f"[E] FP8/FP8’s excess NLL over native was {native['mean']:+.5f} nat/token, with a one-sided 97.5% upper bound of {native['upper_975']:+.5f}. The registered 2% threshold corresponds to {math.log(1.02):.5f} nat/token. This supplementary panel was sized for feasibility. The principal three-/four-bit noninferiority study retains its own frozen design.",
           f"[E] Holding FP8 dispatch fixed, changing from FP8 combines to predictive two-bit combines reduced total bytes per target by {100*(1-stats['fp8_shared32_single']['total']/stats['fp8_fp8']['total']):.1f}%. The paired change in NLL was {lower['nll']['mean']:+.5f} nat/token [nominal 95% {lower['nll']['paired95_bootstrap'][0]:+.5f}, {lower['nll']['paired95_bootstrap'][1]:+.5f}]. Next-token accuracy changed by {100*lower['accuracy']['mean']:+.2f} percentage points. This smaller-packet operating point remains a bandwidth–quality trade-off.",
           '[F] The absolute results and every pairwise contrast are available below. Complete packet bytes describe the application representation under this placement. They exclude physical collective padding, count exchange and link headers. Inference latency and GPU network performance require the corresponding implementations and hardware. [All paired contrasts](results/secondary/summary.json) · [Per-article records](results/secondary)']
    (HERE/'FRESH_RESULTS.md').write_text('\n\n'.join(lines)+'\n')
if __name__=='__main__':main()

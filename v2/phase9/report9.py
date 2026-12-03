from core9 import *
import os,re
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
def main():
    result=read(H/'inference.json');lock=read(H/'freeze.json')
    strong=all(s['arms'].get('B',{}).get('passes',False) for s in result.values())
    partial=all(s['arms']['A']['passes'] for s in result.values())
    decision='Strong' if strong else 'Partial' if partial else 'Fail'
    if strong: verdict='Both hybrid finalists met both registered endpoints.'
    elif partial: verdict='Both lossless-only arms met their registered endpoint; the hybrid did not clear both models.'
    else: verdict='The cross-model success criteria were missed. The decisions below show which individual model and arm claims passed.'
    rows=[];ctx=[];bench=[];dev=[];methods=[];samples=[];legrows=[];mix=[]
    fig,axes=plt.subplots(1,2,figsize=(11,4.5),layout='constrained')
    for ax,(m,s),d,w,old in zip(axes,result.items(),(16,24),(2048,1024),[(.122582,.007205),(.111650,.008093)]):
        name='OLMoE' if m=='olmoe' else 'Granite';tab=read(H/'tables'/f'{m}.json');g=tab['best']
        for group,(raw,coded) in tab['scores'].items():
            nt=2*d*(w//int(group))
            ctx.append(f'| {name} | {group} | {100*(1-coded/raw):.2f}% | {nt*512/1048576:.3f} | {nt*5120/1048576:.3f} |')
        audit=read(H/'audit.json')[m]['legs_bytes']
        for k,(ds,cb) in audit.items():legrows.append(f'| {name} | {k} | {ds:,} | {cb:,} |')
        for k,v in s['arms'].items():
            q,lo,hi=v['savings'];n,a,b=v['excess']; passed='reference' if k=='base' else 'pass' if v['passes'] else 'fail'
            rows.append(f'| {name} | {k} | {v["total_bytes"]:,} | {100*q:.2f}% [{100*lo:.2f}, {100*hi:.2f}] | {n:+.5f} [{a:+.5f}, {b:+.5f}] | {passed} |')
            ax.errorbar(q*100,n,xerr=[[100*(q-lo)],[100*(hi-q)]],yerr=[[n-a],[b-n]],fmt='o');ax.annotate('FP8' if k=='base' else k,(100*q,n),xytext=(3,6),textcoords='offset points')
        ax.scatter(100*old[0],old[1],marker='x',color='gray');ax.annotate('V1.5 (prior panel)',(100*old[0],old[1]),xytext=(-45,7),textcoords='offset points')
        ax.axhline(np.log1p(.005),ls='--',color='gray',lw=.7);ax.set(title=name,xlabel='Total bytes saved vs joint FP8 (%)',ylabel='Excess NLL (nat/target)');ax.margins(.18)
        for k,v in lock['development'][m].items():
            if k!='base':dev.append(f'| {name} | {k} | {v["excess"]:+.5f} | {100*v["saving"]:.2f}% |')
        win=lock['finalists'][m]
        if win:
            levels=read(H/'sensitivity'/f'{m}.json')['schedules'][win]
            picked=[str(i)+(' predictive' if l['pred'] else ' ordinary') for i,l in enumerate(levels) if l['return']=='fit4']
            methods.append(name+' switched layers '+', '.join(picked)+'.')
        else:methods.append(name+' had no eligible hybrid.')
        for leg in ('dispatch','combine'):
            for nmsg in (96,1024):
                t=read(H/'metal'/f'{m}-{leg}-{nmsg}.json')
                bench.append(f'| {name} | {leg} | {nmsg} | {t["encode_GBs"]:.3f} | {t["decode_GBs"]:.3f} | {t["break_even_GBs"]:.3f} |')
        for nmsg in (96,1024):
            legs=[read(H/'metal'/f'{m}-{leg}-{nmsg}.json') for leg in ('dispatch','combine')]
            elapsed=sum(np.median(x['times_us'],axis=0).sum() for x in legs)
            threshold=sum(x['raw']-x['coded'] for x in legs)/elapsed/1000
            mix.append(f'| {name} | {nmsg} | {threshold:.3f} |')
        samples.append(f'{name}: {s["articles"]} articles, {s["tokens"]:,} targets')
    fig.savefig(H/'pareto.png',dpi=180);plt.close(fig)
    text=f'''# Rectification V2 · Phase 9

**[E] Outcome: {decision}.** {verdict} Fresh confirmation covered {'; '.join(samples)}. A's entire logit tensors were bit-identical to uncoded joint FP8 on every article. Counts are actual application bytes over both legs.

| Model | Arm | Total bytes | Fraction saved, 97.5% interval (%) | Excess NLL, 97.5% interval | Decision |
|---|---|---:|---:|---:|---|
'''+ '\n'.join(rows)+'''

[D] A requires a savings lower bound of at least 10%. B requires at least 15% and an excess-loss upper bound below ln(1.005) = 0.004988. Intervals use paired article influences with a Bonferroni-adjusted one-sided error of 0.0125. [Preregistered rule and power assumptions](PROTOCOL.md) · [Frozen methods](freeze.json)

![Quality and bytes compared with joint FP8](pareto.png)

| Model | Arm | Dispatch bytes | Combine bytes |
|---|---|---:|---:|
'''+ '\n'.join(legrows)+'''

## Development selection

[F] Four table models shared the same four-state byte-rANS implementation. Each was calibrated on 24 separate articles. The 12 development articles were used only for selection. Smaller groups add position context within a layer and direction. The frequencies, cumulatives and inverse decode lookup are fixed before confirmation.

| Model | Channels per table | Total development saving | Frequency storage (MiB) | Runtime tables (MiB) |
|---|---:|---:|---:|---:|
'''+ '\n'.join(ctx)+'''

[D] Sizes are per complete replica. Eight full replicas require eight times this storage. Installing seven additional replicas transfers seven frequency sets plus any deployment metadata. Online traffic excludes installation. Each FP8 record pays for its original header, routes, scales, four terminal states, a length and 128-byte alignment. The ordinary joint FP8 and fitted four-bit records retain their original unpadded pitches.

[E] The earlier exploratory coder reported 14.14% and 10.87% development savings. This experiment changed the calibration articles and used four interleaved states per packet. The smaller context groups improved savings within this format. The difference from the earlier study does not isolate the cost of either change. [Earlier exploratory report](../fp8_entropy/REPORT.md)

[E] '''+' '.join(methods)+''' Layer indices start at zero. Full-model development loss, including all downstream rerouting, determined eligibility. The distortion ranking is a local proxy computed on reconstructed FP8 development returns.

| Model | Switched returns | Excess NLL | Total bytes saved |
|---|---:|---:|---:|
'''+ '\n'.join(dev)+'''

## Apple M4 codec timing

| Model | Leg | Messages | Encode GB/s | Decode GB/s | Break-even link GB/s |
|---|---|---:|---:|---:|---:|
'''+ '\n'.join(bench)+'''

[E] Rates use original packet bytes divided by median M4 command-buffer time over 11 trials after three warm-ups. Layer 5 real development packets are replayed in homogeneous buckets (single-expert dispatch, grouped combine). Timings include sender packing and compaction, receiver offset scanning, decoding and side-field copies. The CPU and Metal encoders emitted identical packed bytes, including padding. The GPU decoder restored each input packet exactly. Allocation, model computation, transport and multi-rank scheduling are outside this microbenchmark.

| Model | Messages per leg | Equal-count two-leg break-even (GB/s) |
|---|---:|---:|
'''+ '\n'.join(mix)+'''

[D] With serial encode, transfer and decode, break-even bandwidth equals bytes saved divided by encode plus decode time. Coding reduces modeled time below a positive threshold; a nonpositive value offers no bandwidth advantage in that workload. Traffic mix, kernel integration and overlap can change the threshold. No NVIDIA or network performance was measured.

## Interpretation and closeout

[F] Phase 8's published finalists saved 12.26% and 11.17% at +0.00721 and +0.00809 nat/token on their own OLMoE and Granite panels. Both missed their quality margins. The gray markers show those published contrasts on separate data. Phase 9's paired intervals use only its fresh panel.

[F] Each source excerpt contained 64 OLMoE tokens. Granite used its own tokenizer on the same excerpt. The article intervals characterize short WikiText excerpts under eight virtual owners. Deployment table setup, lower-level network framing and transport behavior require a separate systems measurement.

[H] Generalization to larger models, fine-tuning with compression and NVIDIA decode speed remain future work. This closes Rectification algorithm development.
'''
    (H/'REPORT.md').write_text(text)
    prior_path=ROOT/'phase8/paper/Every_Bit_Counts.md'
    def rebase(match):
        link=match.group(1)
        if '://' in link or link.startswith('#'):return match.group(0)
        return ']('+os.path.relpath(prior_path.parent/link,H)+')'
    prior=re.sub(r'\]\(([^)]+)\)',rebase,prior_path.read_text())
    marker='## What development selected'
    assert marker in prior
    update=text.replace('# Rectification V2 · Phase 9','## Final Phase 9 experiment on coded joint FP8',1)
    (H/'Every_Bit_Counts.md').write_text(prior.replace(marker,update+'\n'+marker,1))
if __name__=='__main__':main()

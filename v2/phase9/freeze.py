from core9 import *
import os,platform
from importlib.metadata import version
def main():
    finalists={};results={};files={}
    for m in ('olmoe','granite'):
        docs=read(ROOT/'phase8/codec/dev/articles.json')['items']
        records=[read(H/'dev'/m/f'{i:04}.json') for i in range(12)]
        assert [d['id'] for d in records]==[d['id'] for d in docs]
        n=sum(r['tokens'] for r in records)
        s={k:{v:sum(r['arms'][k][v] for r in records) for v in ('bytes','nll')} for k in records[0]['arms']}
        results[m]={k:dict(excess=(v['nll']-s['base']['nll'])/n,saving=1-v['bytes']/s['base']['bytes']) for k,v in s.items()}
        ok=[k for k in s if k!='base' and results[m][k]['excess']<=.002]
        finalists[m]=min(ok,key=lambda k:(s[k]['bytes'],s[k]['nll'],int(k))) if ok else None
        best=read(H/'tables'/(m+'.json'))['best']
        for p in [H/'tables'/f'{m}-{best}.npy',H/'tables'/(m+'.json'),H/'sensitivity'/(m+'.json'),*sorted((H/'dev'/m).glob('*.json'))]:files[str(p.relative_to(H))]=sha(p)
    for n in ('fresh.json','cal.json','PROTOCOL.md','score.py','core9.py','wire.cpp','wire.metal','metal9.py','panels9.py','rank.py','calibration.py','freeze.py','infer9.py'):files[n]=sha(H/n)
    dependencies=['phase8/design/checkpoints.json','phase8/codec/live.py','phase8/codec/packets.py',
                  'phase7/frontier/model.py','phase6/sideinfo/protocol.py','phase6/resident/timer.py',
                  'phase6/resident/timer.mm','phase8/open/historical_exclusions.json',
                  'phase8/codec/dev/articles.json','v2/fp8_entropy/analyze.py','v2/fp8_entropy/capture.py']
    for dep in dependencies:
        path=ROOT/dep
        files[os.path.relpath(path,H)]=sha(path)
    environment=dict(macOS=platform.mac_ver()[0],cpu=subprocess.check_output(['sysctl','-n','machdep.cpu.brand_string'],text=True).strip(),
                     python=sys.version,packages={p:version(p) for p in ('torch','transformers','numpy','mpmath','tokenizers','matplotlib')})
    obj=dict(files=files,finalists=finalists,development=results,environment=environment)
    p=H/'freeze.json'
    if p.exists():assert obj==read(p)
    else:save(p,obj)
if __name__=='__main__':main()

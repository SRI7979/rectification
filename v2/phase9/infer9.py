"""Paired ratio endpoints and multiplicity-adjusted article-level intervals."""
from core9 import *
import mpmath as mp
import math
def interval(a,b):
    n=len(a);r=sum(a)/sum(b);se=((a-r*b)/b.mean()).std(ddof=1)/math.sqrt(n)
    t=float(mp.findroot(lambda x:mp.betainc((n-1)/2,.5,0,(n-1)/(n-1+x*x),regularized=True)/2-.0125,2.25))
    return [float(r),float(r-t*se),float(r+t*se)]
def main():
    results={}
    for m,n in [('olmoe',416),('granite',368)]:
        rows=[read(H/'confirm'/m/f'{j:04}.json') for j in range(n)]
        assert [r['id'] for r in rows]==[d['id'] for d in read(H/'fresh.json')[:n]]
        assert all(r['logit_exact'] for r in rows)
        tok=np.array([r['tokens'] for r in rows]);data={}
        def vals(k,v):return np.array([r['arms'][k][v] for r in rows])
        for k in rows[0]['arms']:
            raw=vals('base','bytes');saving=interval(raw-vals(k,'bytes'),raw)
            excess=interval(vals(k,'nll')-vals('base','nll'),tok)
            data[k]=dict(savings=saving,excess=excess,total_bytes=int(vals(k,'bytes').sum()),nll=vals(k,'nll').sum()/tok.sum(),
                 passes=(saving[1]>=.10 if k=='A' else saving[1]>=.15 and excess[2]<math.log1p(.005) if k=='B' else None))
        results[m]=dict(arms=data,tokens=int(tok.sum()),articles=n)
    save(H/'inference.json',results)
if __name__=='__main__':main()

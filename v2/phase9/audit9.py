"""Check source separation, table selection, confirmation arithmetic and all article checkpoints."""
from core9 import H, ROOT, read, save, np

def spans(row):
    ids = row['ids']
    return {tuple(ids[i:i+32]) for i in range(len(ids)-31)}

def main():
    dev = read(ROOT/'phase8/codec/dev/articles.json')['items']
    cal, fresh = read(H/'cal.json'), read(H/'fresh.json')
    seen_titles, seen_spans = set(), set()
    for row in [*dev,*cal,*fresh]:
        assert row['cluster'] not in seen_titles
        seen_titles.add(row['cluster'])
        windows = spans(row)
        assert windows.isdisjoint(seen_spans)
        seen_spans.update(windows)
    result = read(H/'inference.json')
    evidence = {}
    for m,n in [('olmoe',416),('granite',368)]:
        for i,row in enumerate(cal):
            with np.load(H/'captures'/m/f'{i:02}.npz') as z:
                assert str(z['article']) == row['id']
        tables = read(H/'tables'/f'{m}.json')
        winner = min(tables['scores'],key=lambda g:(tables['scores'][g][1],-int(g)))
        assert int(winner) == tables['best'] and len(tables['scores']) == 4
        frozen = read(H/'freeze.json')
        eligible = [( -v['saving'],v['excess'],int(k),k) for k,v in frozen['development'][m].items()
                    if k != 'base' and v['excess'] <= .002]
        assert (min(eligible)[-1] if eligible else None) == frozen['finalists'][m]
        sums = {}
        for i,row in enumerate(fresh[:n]):
            r = read(H/'confirm'/m/f'{i:04}.json')
            assert r['id'] == row['id'] and r['logit_exact']
            assert r['arms']['A']['nll'] == r['arms']['base']['nll']
            assert r['arms']['A']['raw'] == r['arms']['base']['bytes']
            for k,v in r['arms'].items():
                assert v['dispatch']+v['combine'] == v['bytes'] and min(v['dispatch'],v['combine']) > 0
                totals = sums.setdefault(k,[0,0])
                totals[0] += v['dispatch']
                totals[1] += v['combine']
        for k,(dispatch,combine) in sums.items():
            assert dispatch+combine == result[m]['arms'][k]['total_bytes']
        evidence[m]=dict(articles=n,legs_bytes=sums)
    save(H/'audit.json',evidence)

if __name__=='__main__':
    main()

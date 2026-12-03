from core9 import *
def inventory():
    paths=sorted(p for p in H.rglob('*') if p.is_file() and p.name!='seal.json')
    assert not any(p.suffix=='.tmp' or '__pycache__' in p.parts for p in paths)
    data=read(H/'inference.json')
    assert (H/'Every_Bit_Counts.md').exists() and (H/'pareto.png').exists()
    for m,n in [('olmoe',416),('granite',368)]:
        assert data[m]['articles']==n and len(list((H/'confirm'/m).glob('*.json')))==n
    for p,v in read(H/'freeze.json')['files'].items():assert sha(H/p)==v
    return {str(p.relative_to(H)):sha(p) for p in paths}
if __name__=='__main__':
    files=inventory();dest=H/'seal.json'
    if dest.exists():assert read(dest)==files
    else:save(dest,files)
    print('Verified',len(files),'files. Seal',sha(dest),flush=True)

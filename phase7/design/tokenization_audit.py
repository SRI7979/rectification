"""Audit rare byte-level token-window edge cases without accessing model outputs."""
import json
from pathlib import Path
from tokenizers import Tokenizer
from common import CACHE,HERE,locked,read,sha


def main():
    olmoe_path=CACHE/'errorledger-olmoe/tokenizer.json';granite_path=CACHE/'rectification-granite-1b/tokenizer.json'
    o=Tokenizer.from_file(str(olmoe_path));g=Tokenizer.from_file(str(granite_path))
    lock=read(HERE/'freeze.json')
    panel={}
    for name in ('panel','panel_deepseek','panel_wp4'):
        p=HERE/f'{name}.json';data=read(p);docs=data['items']
        assert data['meta']['tokenizer_sha256']=={'olmoe':sha(olmoe_path),'granite':sha(granite_path)}
        affected=[];retokenized=[];gr=[]
        for index,row in enumerate(docs):
            text=row['text'];oi=row['ids']
            decoded=o.decode(oi,skip_special_tokens=False)
            if decoded!=text:
                affected.append(dict(document=row['id'],index_zero_based=index,
                                decoded_has_replacement='\ufffd' in decoded and '\ufffd' not in text))
            if o.encode(text,add_special_tokens=False).ids!=oi:retokenized.append(index)
            if g.encode(text,add_special_tokens=False).ids!=row['granite_ids']:gr.append(index)
        assert not gr
        n_by_model={str(n):sum(x<n for x in retokenized) for n in lock['looks']}
        panel[name]=dict(n=len(docs),panel_sha256=sha(p),olmoe_retokenizes_differently=len(retokenized),
                        retokenized_count_at_prefix=n_by_model,
                        olmoe_decodes_to_different_text=affected,granite_retokenized_mismatch_count=len(gr))
    obj=dict(freeze=sha(HERE/'freeze.json'),source=sha(__file__),
             scope='Input representation audit only. All originally frozen IDs remain in their assigned analysis.',
             panels=panel)
    locked(HERE/'tokenization_audit.json',obj)
    print(json.dumps({k:[q['olmoe_retokenizes_differently'],q['olmoe_decodes_to_different_text']] for k,q in panel.items()},indent=2))


if __name__=='__main__':main()

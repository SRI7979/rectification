"""Independent article-membership audit using tokenizer offsets and the raw rows."""
import argparse
from bisect import bisect_right
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from transformers import AutoTokenizer


def main(cache,run):
    root=Path(__file__).resolve().parent.parent
    rows=pq.read_table(cache/"test.parquet")["text"].to_pylist()
    positions=[];names=[];pos=0
    for row in rows:
        words=row.split()
        if len(words)>=3 and words[0]==words[-1]=="=" and "=" not in words[1:-1]:
            positions.append(pos);names.append(row.strip())
        pos+=len(row)+2
    tokenizer=AutoTokenizer.from_pretrained(cache,local_files_only=True)
    encoded=tokenizer("\n\n".join(rows),return_offsets_mapping=True,add_special_tokens=False,verbose=False)
    ids=encoded["input_ids"]; offsets=encoded["offset_mapping"]
    def articles(s,n):
        return {bisect_right(positions,offsets[i][0])-1 for i in range(s,s+n)}
    old=json.loads((root/"olmoe/results/manifest.json").read_text())["window_starts"]
    original=np.load(root/"olmoe/results/input_ids.npy")
    pilot=set()
    for s,v in zip(old,original):
        assert ids[s:s+len(v)]==v.tolist()
        pilot.update(articles(s,len(v)))
    final=set()
    for row in json.loads((run/"wiki_inputs.json").read_text())["items"]:
        s=int(row["id"])
        assert ids[s:s+len(row["ids"])]==row["ids"]
        art=articles(s,len(row["ids"]))
        assert len(art)==1 and names[next(iter(art))]==row["cluster"]
        final.update(art)
    assert pilot.isdisjoint(final)
    return dict(test_articles=len(names),distinct_pilot_articles=len(pilot),
                distinct_frozen_articles=len(final),shared_articles=len(pilot&final),
                all_token_ids_verified=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("cache",type=Path);p.add_argument("run",type=Path)
    a=p.parse_args();print(json.dumps(main(a.cache,a.run),indent=2))

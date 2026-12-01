"""Check project-level holdout separation independently from the sampling code."""
from bisect import bisect_right
import re
import numpy as np
import pyarrow.parquet as pq
from transformers import AutoTokenizer
from common import ROOT,V1,OUT,CACHE,read,locked,filehash

def main():
    assert (OUT/"freeze.json").exists()
    rows=pq.read_table(CACHE/"test.parquet")["text"].to_pylist()
    positions=[];titles=[];offset=0
    for row in rows:
        stripped=row.strip()
        if stripped.startswith("= ") and stripped.endswith(" =") and stripped.count("=")==2:
            titles.append(stripped);positions.append(offset)
        offset+=len(row)+2
    inputs=AutoTokenizer.from_pretrained(CACHE,local_files_only=True)("\n\n".join(rows),return_offsets_mapping=True,
                  add_special_tokens=False,verbose=False)
    ids=inputs["input_ids"]
    offsets=inputs["offset_mapping"]
    def membership(s,expected):
        assert ids[s:s+len(expected)]==expected
        return {bisect_right(positions,offsets[k][0])-1 for k in range(s,s+len(expected))}
    pilot=set()
    old=read(ROOT/"olmoe/results/manifest.json")
    for s,seq in zip(old["window_starts"],np.load(ROOT/"olmoe/results/input_ids.npy")):pilot.update(membership(s,seq.tolist()))
    def article_set(manifest):
        out=set()
        for row in read(manifest)["items"]:
            art=membership(int(row["id"]),row["ids"])
            assert len(art)==1 and titles[next(iter(art))]==row["cluster"];out.update(art)
        return out
    v1=article_set(V1/"results/wiki_inputs.json");p3=article_set(OUT/"wiki_inputs.json")
    assert p3.isdisjoint(pilot|v1)
    def unique(manifest):
        rows=read(manifest)["items"]
        seq={tuple(i["ids"]) for i in rows};keys={i["id"] for i in rows}
        assert len(rows)==len(seq)==len(keys)
        return seq,keys
    facts={}
    for oldsplit,new in [("lambada","lambada"),("arc","arc_challenge")]:
        prev,old_ids=unique(V1/f"results/{oldsplit}_inputs.json");cur,keys=unique(OUT/f"{new}_inputs.json")
        assert cur.isdisjoint(prev) and old_ids.isdisjoint(keys)
        facts[new]=dict(previous=len(prev),current=len(cur),common_ids=0,common_scored_input_sequences=0)
    books=read(OUT/"pg19_inputs.json")["items"]
    assert len({r["cluster"] for r in books})==len(books)==12 and all(len(r["ids"])==256 for r in books)
    locked(OUT/"split_audit.json",dict(freeze_sha256=filehash(OUT/"freeze.json"),wiki_total=len(titles),
           wiki_pilot=len(pilot),wiki_v1=len(v1),wiki_phase3=len(p3),overlap_articles=0,
           exact_wiki_token_sequences_verified=True,pg_test_books=len(books),**facts))
if __name__=="__main__":main()

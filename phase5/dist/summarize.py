"""Aggregate disjoint request-owning rank records for the physical full-model preflight."""
from pathlib import Path
from collections import defaultdict
from math import sqrt,exp
import argparse
from shared import read,save_json,file_sha

def summary(folder):
    first=read(folder/"rank0.json");world=first["settings"]["world"];allrows=[read(folder/f"rank{i}.json") for i in range(world)]
    from dist_runner import software
    assert all(r["passed"] and r["settings"]["software"]["inference"]==file_sha(Path(__file__).with_name("inference.py"))
               and r["settings"]["software"]["protocol"]==software(r["settings"]["backend"]) for r in allrows)
    docs=[d for r in allrows for d in r["settings"]["local_ids"]];assert len(set(docs))==len(docs)
    metrics={}
    for c in first["quality"]:
        xs=[r["quality"][c] for r in allrows];n=sum(x["tokens"] for x in xs);loss=sum(x["nll"]*x["tokens"] for x in xs)/n
        s=dict(predicted_tokens=n,mean_nll=loss,perplexity=exp(loss),next_token_accuracy=sum(x["correct"] for x in xs)/n,
               greedy_token_ids=[y for x in xs for y in x["generated_token_ids_by_sequence"]])
        if c!="native":
            miss,total=map(sum,zip(*(x["routing_missed_and_total"] for x in xs)))
            s.update(logit_rmse=sqrt(sum(x["ref_logit_squared_error"] for x in xs)/sum(x["logit_elements"] for x in xs)),
                fraction_unretained_expert_slots=miss/total,greedy_agree=sum(x["generated_exact_positions_vs_native"] for x in xs),
                greedy_total=sum(len(y) for y in s["greedy_token_ids"]),grouped_control_parity=all(x["grouped_parity"] for x in xs) if c=="fp32_residual" else None,
                per_request_batch_aggregate=dict(dispatch_bytes_including_padding=sum(x["local_dispatch_bytes_including_padding"] for x in xs),
                    return_bytes=sum(x["local_return_bytes"] for x in xs),count_exchange_bytes=sum(x["local_count_exchange_bytes"] for x in xs),
                    ledger_bytes_across_ranks=sum(x["local_peak_ledger_bytes"] for x in xs)))
        metrics[c]=s
    return dict(model=first["settings"]["model"],processes=world,articles=docs,metrics=metrics,
        rank_files={f"rank{i}.json":file_sha(folder/f"rank{i}.json") for i in range(world)},
        scope="Two-rank development engineering check. Greedy positions follow each method's own trajectory.")
if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--quality",type=Path,required=True);ap.add_argument("--output",type=Path,required=True)
    a=ap.parse_args();save_json(a.output,summary(a.quality))

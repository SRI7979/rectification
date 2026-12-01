"""Summarize the exact greedy trajectories and the fixed answer-choice diagnostic."""
from analysis import *
from tables import emit,fmt,ALIASES

def compare(left,right):
    assert len(left)==len(right)==6
    prefix=next((i for i,(a,b) in enumerate(zip(left,right)) if a!=b),len(left))
    return dict(equal_positions=sum(a==b for a,b in zip(left,right)),common_prefix=prefix,entire=left==right)
def main():
    doc=["# Generation stability and task checks",
         "[F] For each architecture two fresh articles supplied a 24-token prefix. Each arm greedily generated six tokens, fed back its own choices and reset its per-forward histories. These tiny paired trajectories diagnose implementation sensitivity. A changed token alters all later conditioning. The tests have limited power to assess generation quality or equivalence."]
    rows=[]
    for m in ("olmoe","granite"):
        data=load(R/"hybrid"/m/"greedy.json");seq={(r["id"],r["name"],r["engine"]):r["generated"] for r in data["rows"]}
        ids=sorted({k[0] for k in seq});names=list(dict.fromkeys(k[1] for k in seq if k[2]=="metal"))
        view=[]
        for n in names:
            own=[compare(seq[i,n,"metal"],seq[i,n,"reference"]) for i in ids]
            native=[compare(seq[i,n,"metal"],seq[i,"native","reference"]) for i in ids]
            row=dict(model=m,arm=n,own_reference_matching_tokens=sum(x["equal_positions"] for x in own),
                own_reference_common_prefix=[x["common_prefix"] for x in own],own_reference_exact_prompts=sum(x["entire"] for x in own),
                native_matching_tokens=sum(x["equal_positions"] for x in native),native_common_prefix=[x["common_prefix"] for x in native])
            rows.append(row);view.append([ALIASES[n],row["own_reference_matching_tokens"],str(row["own_reference_common_prefix"]),
                                        row["native_matching_tokens"],str(row["native_common_prefix"])])
        doc+=["## "+model_label(m),emit(["Metal candidate","Matches own CPU /12","Common prefix /6 per prompt","Matches native /12","Native prefix /6 per prompt"],view)]
    save(R/"greedy_summary.json",rows)
    arc=load(R/"arc/summary.json");doc+=["## OLMoE ARC-Challenge",
        "[E] This diagnostic reuses the first 32 questions and the frozen prompt and answer-letter scoring rule. It compares implementation behavior on an archived reasoning panel. The 95% paired intervals resample questions and are unadjusted.",
        emit(["Candidate","Correct /32","Mean choice NLL","Accuracy difference vs rotated ordinary","Paired 95%"],[
            [ALIASES[n],r["correct"],fmt(r["mean_choice_nll"],3),fmt(r["delta_accuracy_vs_rotated"],3),f'[{fmt(r["paired95"][0],3)}, {fmt(r["paired95"][1],3)}]'] for n,r in arc.items()]),
        "[F] Counts include every planned prompt and choice test. The distributed CPU harness additionally exercises KV-cached decoding. [OLMoE token sequences](hybrid/olmoe/greedy.json) · [Granite token sequences](hybrid/granite/greedy.json) · [Per-question choice records](arc) · [Distributed entry point](../dist/inference.py)"]
    (R/"GENERATION.md").write_text("\n\n".join(doc)+"\n")
if __name__=="__main__":main()

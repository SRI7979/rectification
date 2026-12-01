"""Bind all planned panels and tests before authorizing WP1 outcome collection."""
from common import ALL,HERE,ROOT,MODELS,RATES,MARGIN,fixed_files,locked,read,sha

def main():
    power=read(HERE/"power.json")
    for name,h in power["phase6_sources"].items():assert sha(ROOT/name)==h
    p6=ROOT/"phase6/sha256.json"
    assert sha(p6)=="17ee9b429208e353cc4be7e8fc47c38a5955e2b43e3773c712944b41e1f357da"
    rate_n={m:{b:v["fixed_n"] for b,v in power["models"][m]["rates"].items()} for m in MODELS}
    looks=sorted(set(power["looks"])|{x for model in rate_n.values() for x in model.values()})
    sources={str(p.relative_to(ROOT)):sha(p) for p in (ROOT/"phase7/frontier/model.py",ROOT/"phase7/frontier/run.py")}
    overall=fixed_files()
    basenames=["panel.json","panel_deepseek.json","panel_wp4.json"]
    manifests=[read(HERE/name) for name in basenames]
    assert all(len(p["items"])==max(looks) for p in manifests)
    titles=[d["cluster"] for p in manifests for d in p["items"]]
    assert len(titles)==len(set(titles))==3*max(looks)
    target=HERE/"freeze.json"
    if not target.exists():
        for m in MODELS:
            if any((ROOT/"phase7/frontier/results"/m).glob("batch*.json")):
                raise RuntimeError("Confirmation data already exists; cannot register this as prospective.")
    plan=dict(seal_phase6=sha(p6),protocol_sha256=sha(HERE/"PROTOCOL.md"),design=overall,wp1_scorer=sources,
              analysis_sha256=sha(HERE/"infer.py"),power_sha256=sha(HERE/"power.json"),wp1_arms=ALL,rate_n=rate_n,
              looks=looks,panel_sha256=sha(HERE/"panel.json"),replication_panel_sha256=sha(HERE/"panel_deepseek.json"),
              wp4_panel_sha256=sha(HERE/"panel_wp4.json"),replication_n=power["rate_n"],wp3_n=power["wp3_n"],
              wp1_margin=MARGIN,wp1_one_sided_alpha_per_candidate=.05/8,wp1_family_size=8,
              nominal_sensitivity_resamples=20000,wp3_margin=.003,wp3_alpha_per_model=.025,
              wp4_gain_fraction=2/3,wp4_max_latency_ratio=.5)
    locked(target,plan)
    print(sha(target),rate_n,looks,flush=True)

if __name__=="__main__":main()

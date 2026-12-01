"""Layer-5 paired development geometry cost calibration for the predeclared R1 decision."""
from bench import *

def estimate(model,folder):
    source=ROOT/"phase8/schedules/results"/(model+"_methods.json")
    schedules=read(source)
    primary="fp8_fp8"
    scores=read(ROOT/"phase8/schedules/results"/(model+"_development_design.json"))
    primary=scores.get("primary",primary)
    if not isinstance(primary,str):raise ValueError(primary)
    schedules[primary]=baselines(model)[primary]
    geometries={}
    def name(s):return "/".join((s["dispatch"],s["return"],str(s["pred"]),str(s["feedback"])))
    methods={k:v for k,v in schedules.items() if k in ("S1","S2","A1","A2","A3",primary)}
    for schedule in methods.values():
        for spec in schedule:geometries[name(spec)]=spec
    class Args:pass
    a=Args();a.selection=None;a.lib=shader()
    rows=run_one(a,model,1024,5,geometries,31,folder)
    traffic_by_layer=traffic(model);w=traffic_by_layer/traffic_by_layer.sum()
    def cost(schedule):return sum(weight*np.asarray(rows["samples"][name(s)]) for s,weight in zip(schedule,w))
    ref=cost(schedules[primary]);result={}
    for k,sch in methods.items():
        t=cost(sch);delta=t[:,0]-ref[:,0];result[k]={"p50_us":np.median(t,0).tolist(),"median_minus_primary_us":float(np.median(delta))}
    path=folder/(model+".json")
    write(path,dict(model=model,primary=primary,stage="descriptive development geometry estimate",method_source=sha(source),
                    geometry_receipt=sha(folder/model/"layer05-n1024.json"),p50_estimate=result,
                    layers_weight_source="Development BF16 remote message counts",weight=w.tolist()))
    print(model,primary,result,flush=True)

if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--models",nargs="+",default=["olmoe","granite"]);ap.add_argument("--output",type=Path,default=HERE/"results/screen");args=ap.parse_args();torch.set_num_threads(1)
    for m in args.models:estimate(m,args.output)

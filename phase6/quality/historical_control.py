"""Register the frozen Phase 3 higher-quality codec alongside the Phase 5 low-metadata version."""
import argparse
import run_quality as study
from wire4 import Arm4

prior=study.read(study.ROOT/"phase3/results/freeze.json")["roles"]
ordinary=Arm4(**prior["3_strongest"])
study.ARMS.update(p3ordinary3=ordinary,p3temporal3=Arm4(**prior["3_cr"]),
                  p3dual3=Arm4(**prior["3_compact_echo"]),p3stateless3=study.predictive(ordinary),
                  p3predictive3=study.predictive(ordinary,True))
def run(model,stage,threads,start=0,end=None):
    if stage=="confirmation":
        return study.run(model,stage,1,threads,start,end)
    dest,manifest=study.paths(model,"dev");docs=study.model_docs(model,manifest)
    net=study.granite_load() if model=="granite" else study.seed_model(study.CACHE4)
    study.torch.set_num_threads(threads)
    study.batch_run(net,model,docs,["native","p3ordinary3","p3temporal3","p3dual3","p3stateless3","p3predictive3"],dest,0,study.filehash(manifest))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("model",choices=["olmoe","granite"])
    p.add_argument("stage",choices=["dev","confirmation"]);p.add_argument("--threads",type=int,default=2)
    p.add_argument("--start",type=int,default=0);p.add_argument("--end",type=int);v=p.parse_args()
    run(v.model,v.stage,v.threads,v.start,v.end)

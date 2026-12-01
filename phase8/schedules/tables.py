"""Export the immutable fixed-step decoder configuration determined solely from FIT."""
import argparse
from pathlib import Path
from policies import MODELS, OUT, read, write


def export(model):
    layers=[]
    for l in range(MODELS[model]):
        row=read(OUT/model/f"layer{l:02}.json")
        modes={k:{"freq":row["entropy"][k+"_fixed"]["freq"],"step":row["entropy"][k+"_fixed"]["fixed_step"]}
               for k in ("ordinary","predict")}
        layers.append({"layer":l,"fit_archive_sha256":row["fit"]["archive_sha256"],"mode":modes})
    write(OUT/f"{model}_tables.json",{"model":model,"width":2048 if model=="olmoe" else 1024,"table_bits":10,"layers":layers})


if __name__=="__main__":
    arg=argparse.ArgumentParser();arg.add_argument("models",nargs="+",choices=tuple(MODELS))
    for name in arg.parse_args().models:export(name)

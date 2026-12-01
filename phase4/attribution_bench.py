"""Held-development isolated decode timings and state-free table cost."""
from dataclasses import replace
import torch
from attribution_bias import OUT,groups
from attribution import conditional_decode,load_table
from codec import Arm,decode,packet
from common import save
from efficiency import bench

@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    for _,layer,x,rows,send,*_ in groups("dev"):
        if layer==8:break
    arm=Arm(codec="offset")
    reports=[]
    for n in (1,96):
        buf=packet(x[:n],arm,rows[:n],send[:n],layer)
        tables=[load_table(skew=s) for s in (False,True)]
        fns={"ordinary":lambda:decode(buf,arm,x.shape[1]),
             "layer_code":lambda:conditional_decode(buf,arm,x.shape[1],layer,tables[0]),
             "layer_code_offset":lambda:conditional_decode(buf,arm,x.shape[1],layer,tables[1])}
        reports.append(dict(messages=n,packet_bytes_per_message=buf.shape[1],measurements=bench(fns,33)))
    save(OUT/"decoder_bench.json",dict(rows=reports,threads=torch.get_num_threads(),layer=layer,
         table_bytes=[t.nbytes for t in tables],logical_added_per_coordinate="one table gather, one multiply, one add",
         offset_added_per_group="one divide and up to three threshold comparisons; one group-index add per coordinate"))

if __name__=="__main__":main()

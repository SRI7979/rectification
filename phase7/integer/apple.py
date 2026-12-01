"""Two endpoint-local tensor programs with offline weights and reusable MPS buffers."""
from functools import lru_cache
from pathlib import Path

import torch

HERE=Path(__file__).resolve().parent


@lru_cache(None)
def shaders():
    return torch.mps.compile_shader((HERE/'predict.metal').read_text())


def put(data):
    return torch.as_tensor(data).to('mps').contiguous()


class IntegerEndpoint:
    def __init__(self, predictor, h, rows, ids, gates, reverse=0):
        # h contains private dispatch rows on the sender, retained unique token rows on the owner.
        n,d=h.shape
        m,k=ids.shape
        self.h=h
        self.m,self.d,self.n=m,d,n
        self.rows,self.ids,self.g=rows,ids,gates
        self.w={key:put(value) for key,value in predictor.q.items()}
        self.ue=put(predictor.exp['U'])
        self.be=put(predictor.exp['b'])
        self.info=put(torch.tensor([d,k,int(predictor.exp['V']),int(predictor.exp['C'])],dtype=torch.int32))
        self.rev=reverse
        self.z=torch.empty((n,32),device='mps',dtype=torch.int8)
        self.zu=torch.empty(n,device='mps',dtype=torch.int32)
        self.mix=torch.empty((m,32),device='mps',dtype=torch.int8)
        self.mu=torch.empty(m,device='mps',dtype=torch.int32)
        self.out=torch.empty((m,d),device='mps',dtype=torch.int32)
        self.lib=shaders()

    def run(self):
        lib=self.lib
        lib.project7(self.h,self.w['V'],self.z,self.zu,self.info,self.rev,threads=self.n*256,group_size=256)
        lib.mix7(self.z,self.zu,self.rows,self.ids,self.g,self.w['C'],self.mix,self.mu,self.info,self.rev,
                 threads=self.m*256,group_size=256)
        lib.expand7(self.mix,self.mu,self.ids,self.g,self.w['U'],self.w['b'],self.ue,self.be,self.out,self.info,self.rev,
                    threads=(self.d,self.m),group_size=(64,1))
        return self.out

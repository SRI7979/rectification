"""Uniform reconstruction with both intercept and slope fitted to each group."""
import torch
def fit(values,bits):
    last=(1<<bits)-1
    lo=values.amin(-1,keepdim=True)
    span=(values.amax(-1,keepdim=True)-lo)/last
    initial=((values-lo)/span.clamp_min(1e-20)).round().clamp(0,last)
    mean=initial.mean(-1,keepdim=True);center=values.mean(-1,keepdim=True)
    d=initial-mean
    slope=((values-center)*d).sum(-1,keepdim=True)/d.square().sum(-1,keepdim=True).clamp_min(1.)
    s=slope.clamp_min(0).half()
    intercept=(center-s.float()*mean).half()
    ids=((values-intercept.float())/s.float().clamp_min(1e-20)).round().clamp(0,last)
    return ids,s,intercept

"""Shared packet fixtures, immutable Phase 4 algorithm mappings and dispatch records."""
from __future__ import annotations
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
import json
import sys
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "phase4"))
from environment4 import read
from study4 import cr, dual, fitted, grouped, rotated, single, wide
from wire4 import parts4

ARMS = {
    "grouped_bf16": grouped, "fitted2": fitted, "rotated2": rotated,
    "phase3_cr": cr(fitted), "rotated_dual": dual(rotated),
    "shared32_plain": replace(fitted, prediction="shared32"),
    "shared32_single": replace(single(fitted, .3), prediction="shared32"),
    "shared32_cr": replace(cr(fitted), prediction="shared32"),
    "wide3_cr": cr(wide), "wide3_plain": wide,
}
def nbytes(t):
    return t.numel() * t.element_size()

def file_sha(path):
    with Path(path).open("rb") as f:
        return __import__("hashlib").file_digest(f, "sha256").hexdigest()

def save_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)

def weight_path(architecture, layer):
    folder = "granite_results" if architecture == "granite" else "prediction_results"
    return ROOT / "phase4" / folder / "models" / "shared32" / f"{layer:02d}.safetensors"

def compact_slot(token, rank, world):
    # Number of preceding global positions minus those placed locally.
    return (token - torch.div(token + world - 1 - rank, world, rounding_mode="floor")).int()

def packet_width(arm, h):
    return sum(parts4(arm, h))

def u16(wire, col):
    return wire[:, col].long() + 256 * wire[:, col+1].long()

def u32(wire, col):
    return u16(wire,col) + 65536 * u16(wire,col+2)

def write_int(buf, col, values, length):
    for j in range(length):
        buf[:,col+j] = (values >> (8*j)) & 255

def route_plan(tokens, ids, gates, rank, world, nexperts, reorder, layer):
    """Only a token's home constructs its route plan. Rows sort by peer for all-to-all."""
    owners = ids.long() // (nexperts//world)
    peers = torch.arange(world, device=ids.device)
    active = (owners[:,:,None] == peers).any(1)
    active[:,rank] = False
    row, sender = torch.where(active)
    # Within a peer, allow a different deterministic arrival order on every layer.
    seq = -row if reorder and layer%2 == 0 else row
    order = (sender*(2*len(tokens)+1) + seq).argsort(stable=True)
    row, sender = row[order], sender[order]
    e, w, counts = route_slots(ids[row],gates[row],owners[row] == sender[:,None])
    return row,sender,e,w,counts

def route_slots(ids,gates,mask):
    order = (~mask).int().argsort(dim=1,stable=True)
    k = mask.sum(1)
    valid = torch.arange(ids.shape[1],device=ids.device)[None,:] < k[:,None]
    return (torch.where(valid,ids.gather(1,order),0).long(),
            torch.where(valid,gates.gather(1,order),0).contiguous(),k)

def dispatch_pack(tokens,sender,e,g,k,h,rank,layer):
    """Preserve native 16+3k+2d bytes, followed by explicit padding to a fixed row pitch."""
    m,d=h.shape; width=16+3*8+2*d
    w=torch.zeros(m,width,device=h.device,dtype=torch.uint8)
    write_int(w,0,tokens,4); write_int(w,4,sender,2)
    write_int(w,6,rank,2); w[:,8]=layer; w[:,10]=k;write_int(w,12,d,2)
    ar=torch.arange(8,device=h.device)
    # Write from broadest to most specific field so padded slot tails are overwritten.
    w[:,16:24]=e.byte()
    w.scatter_(1,16+k[:,None]+torch.arange(16,device=h.device),g.contiguous().view(torch.uint8))
    w.scatter_(1,16+3*k[:,None]+torch.arange(2*d,device=h.device),h.contiguous().view(torch.uint8))
    return w

def dispatch_unpack(w,d):
    k=w[:,10].long();i=torch.arange(8,device=w.device)
    e=w[:,16:24].long()
    g=w.gather(1,16+k[:,None]+torch.arange(16,device=w.device)).contiguous().view(torch.bfloat16)
    h=w.gather(1,16+3*k[:,None]+torch.arange(2*d,device=w.device)).contiguous().view(torch.bfloat16)
    valid=i[None,:]<k[:,None]
    return u32(w,0),u16(w,4),u16(w,6),torch.where(valid,e,0),torch.where(valid,g,0),k,h

def prediction(h,e,g,p,home_row=None):
    """Current dispatch only. A home can project each token once, including across peer groups."""
    d=h.shape[1]
    if not len(e):return torch.empty((0,d),device=h.device)
    xf=h.float()@p["V"].float()
    if home_row is not None: xf=xf[home_row]
    b=torch.zeros((len(e),d),device=h.device)
    z=torch.zeros_like(xf)
    for j in range(e.shape[1]):
        b+=p["b"][e[:,j]].float()*g[:,j,None].float()
    # Frozen prediction.grouped accumulates latent terms in ascending expert order.
    order=e.argsort(dim=1,stable=True)
    es=e.gather(1,order);gs=g.gather(1,order)
    for j in range(es.shape[1]):
        z+=torch.bmm(xf[:,None,:],p["C"][es[:,j]].float()).squeeze(1)*gs[:,j,None].float()
    return b+z@p["U"].float()

def private_expert_sum(tokens,e,g,fixture,nexperts):
    """Trace replay of rank-owned experts. Gate multiplication and sender sum happen here."""
    dim=fixture["expert_raw"].shape[-1]
    y=torch.zeros(len(tokens),dim,device=tokens.device)
    if not len(tokens) or not len(fixture["expert_key"]):return y.bfloat16()
    keys=fixture["expert_key"]
    idx=torch.searchsorted(keys,tokens[:,None]*nexperts+e).clamp_max(len(keys)-1)
    for j in range(e.shape[1]):
        y+=(fixture["expert_raw"][idx[:,j]]*g[:,j,None]).float()
    return y.bfloat16()

def rotations(arm,h):
    return 1 if arm.rot else 0

def check_dispatch(wire,tokens,sender,home,e,g,k,h,layer,rank,world,nexperts):
    if not len(wire):return
    assert ((k>0)&(k<=8)).all() and (sender==rank).all() and (home==tokens%world).all() and (home!=rank).all()
    assert (wire[:,8]==layer).all() and (wire[:,9]==0).all() and (u16(wire,12)==h.shape[1]).all()
    assert (wire[:,11]==0).all() and (u16(wire,14)==0).all()
    assert (((e//(nexperts//world)==rank) | (torch.arange(8,device=e.device)>=k[:,None])).all())
    logical=16+3*k+2*h.shape[1]
    assert (wire.masked_select(torch.arange(wire.shape[1],device=wire.device)>=logical[:,None])==0).all()

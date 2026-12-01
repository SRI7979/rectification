"""Bit-specified dyadic rank-32 predictor. Input and output conversion uses raw bits."""
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parents[2]
RANK = 32


def floor_log2(x):
    x = np.asarray(x, dtype=np.uint32).copy()
    out = np.zeros_like(x)
    for n in (16, 8, 4, 2, 1):
        take = (x >> np.uint32(n)) != 0
        x = np.where(take, x >> np.uint32(n), x)
        out += np.where(take, np.uint32(n), np.uint32(0))
    return out.astype(np.int32)


def byte_shift(m):
    """Smallest integer s such that m <= 127*2**s. Zero has conventional shift zero."""
    m = np.asarray(m, dtype=np.uint32)
    s = floor_log2(m) - 6
    lhs = m << np.maximum(-s, 0).astype(np.uint32)
    rhs = np.uint32(127) << np.maximum(s, 0).astype(np.uint32)
    return np.where(m == 0, 0, s + (lhs > rhs)).astype(np.int32)


def rounded_shift(v, right):
    """RNE of signed v / 2**right, including exact left shifts of bounded live values."""
    v = np.asarray(v, dtype=np.int32)
    right = np.asarray(right, dtype=np.int32)
    mag = np.abs(v).astype(np.uint32)
    sh = np.clip(right, 1, 31).astype(np.uint32)
    half = np.uint32(1) << (sh - np.uint32(1))
    q = mag >> sh
    rem = mag & ((half << np.uint32(1)) - np.uint32(1))
    inc = (rem > half) | ((rem == half) & ((q & 1) != 0))
    r = np.where(right >= 32, 0, q + inc)
    l = mag << np.clip(-right, 0, 31).astype(np.uint32)
    val = np.where(right > 0, r, l).astype(np.int32)
    return np.where(v < 0, -val, val)


def parts(bits):
    bits = np.asarray(bits, dtype=np.uint16)
    exp = ((bits >> 7) & 255).astype(np.int32)
    if (exp == 255).any():
        raise ValueError("Nonfinite BF16 input")
    sig = ((bits & 127).astype(np.int32) + 128 * (exp != 0))
    return np.where(bits & 0x8000, -sig, sig), np.maximum(exp, 1) - 134


def raw(t):
    if t.device.type != 'cpu' or t.dtype != torch.bfloat16:
        raise ValueError('Supply a CPU BF16 tensor to the reference')
    return t.contiguous().view(torch.uint16).numpy()


def quantize_bf16(bits, axis):
    bits = np.asarray(bits, dtype=np.uint16)
    peak = np.max(bits & 0x7fff, axis=axis, keepdims=True)
    sig, exp = parts(peak)
    unit = np.where(peak != 0, exp + byte_shift(sig), 0).astype(np.int32)
    sig, exp = parts(bits)
    q = rounded_shift(sig, unit - exp)
    assert np.max(np.abs(q), initial=0) <= 127
    return np.ascontiguousarray(q, dtype=np.int8), unit


def requant(v, unit):
    peak = np.max(np.abs(v), axis=-1, keepdims=True)
    shift = byte_shift(peak)
    q = rounded_shift(v, shift)
    return q.astype(np.int32), np.where(peak == 0, 0, unit + shift).astype(np.int32)


def to_f32_bits(v, unit):
    """Encode an exact signed dyadic, including IEEE RNE subnormal rounding and overflow."""
    a = np.abs(v).astype(np.uint32)
    top = floor_log2(a)
    e = top + unit
    # |v| after adding expanded and bias terms is below 2**20.
    mant = a << np.clip(23 - top, 0, 23).astype(np.uint32)
    norm = ((np.clip(e+127, 0, 254).astype(np.uint32) << 23) | (mant & 0x7fffff))
    sub = rounded_shift(a.astype(np.int32), -149-unit).astype(np.uint32)
    val = np.where(e > 127, np.uint32(0x7f800000), np.where(e < -126, sub, norm))
    return np.where(a == 0, np.uint32(0), val | ((v < 0).astype(np.uint32) << 31))


def weight_path(model, layer):
    roots = {'olmoe': 'prediction_results', 'granite': 'granite_results'}
    return ROOT/'phase4'/roots[model]/'models'/'shared32'/f'{layer:02}.safetensors'


class FrozenPredictor:
    def __init__(self, tensors):
        self.q, self.exp = {}, {}
        for key, value in tensors.items():
            axis = 0 if key in ('U', 'b') else None
            quant, scale = quantize_bf16(raw(value), axis)
            self.q[key] = quant
            self.exp[key] = scale.squeeze()
        self.i = {k:v.astype(np.int32) for k,v in self.q.items()}
        self.d, rank = self.q['V'].shape
        if rank != 32 or self.d > 2048:
            raise ValueError('Unsupported dimension')

    def evaluate(self, h, ids, g, reverse=False):
        gates = raw(g)
        e = ids.numpy() if isinstance(ids,torch.Tensor) else ids
        n, k = e.shape
        if h.shape != (n,self.d) or g.shape != (n,k) or k > 8:
            raise ValueError('Invalid prediction shape')
        if not n:
            return torch.empty(0,self.d,dtype=torch.float32)
        if (gates > 0x3f80).any():
            raise ValueError('Gates must be BF16 in [0,1]')
        e = np.where(gates != 0, e, 0)
        if np.any((e < 0) | (e >= len(self.q['C']))):
            raise ValueError('Invalid active expert')
        qs, ge = parts(gates)
        gi = rounded_shift(qs, -9-ge)
        x, xe = quantize_bf16(raw(h), 1)
        v,c,u,b = (self.i[key] for key in ('V','C','U','b'))
        x = x.astype(np.int32)
        if reverse:
            x,v=x[:,::-1],v[::-1]
        z, ze = requant(x @ v, xe+self.exp['V'])
        mix = np.zeros((n,RANK), dtype=np.int32)
        bias = np.zeros((n,self.d),dtype=np.int32)
        for j in (reversed(range(k)) if reverse else range(k)):
            left, right = z,c[e[:,j]]
            if reverse:
                left,right=left[:,::-1],right[:,::-1,:]
            dot = np.matmul(left[:,None,:],right)[:,0,:]
            mix += dot * gi[:,j,None]
            bias += b[e[:,j]] * gi[:,j,None]
        mixed, me = requant(mix, ze+self.exp['C']-9)
        expansion = mixed[:,::-1] @ u[::-1] if reverse else mixed @ u
        de, be = me+self.exp['U'], self.exp['b']-9
        dst = np.maximum(de, be)
        value = rounded_shift(expansion, dst-de) + rounded_shift(bias, dst-be)
        return torch.from_numpy(to_f32_bits(value, dst).view(np.float32))

    def sender(self, hidden, ids, gates, sender=None):
        return self.evaluate(hidden, ids, gates)

    def home(self, hidden, ids, gates, sender=None):
        # Both endpoints start with their own decoded dispatch operands.
        return self.evaluate(hidden, ids, gates)


@lru_cache(maxsize=40)
def get_predictor(model,layer):
    return FrozenPredictor(load_file(str(weight_path(model,layer))))


@lru_cache(maxsize=40)
def get_predictor(model, layer):
    return FrozenPredictor(load_file(str(weight_path(model, layer))))

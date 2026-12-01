"""Operations shared by the fixed-message and live-model development interventions."""
from pathlib import Path
import sys
import torch

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "rectification_v1"))
from method import encode


def codec(y):
    return encode(y, 2, 32, "affine", 2)


def grouped(values, ids, ranks, tokens, exclude_coarse_home=False):
    """group accepts eight BF16 weighted expert slots per sampled token."""
    n, _, h = values.shape
    owners = ids.long() // (64 // ranks)
    keys = torch.arange(n)[:, None] * ranks + owners
    mask = torch.ones_like(keys, dtype=torch.bool)
    if exclude_coarse_home:
        mask = ids.long() // 8 != (tokens % 8)[:, None]
    active, inv = keys[mask].unique(sorted=True, return_inverse=True)
    vectors = torch.zeros(len(active), h).index_add_(0, inv, values[mask].float()).bfloat16().float()
    rows, owner = active // ranks, active % ranks
    remote = torch.ones_like(active, dtype=torch.bool) if exclude_coarse_home else owner != tokens[rows] % ranks
    return rows, owner, vectors, remote


def feedback(rule, age, y, previous_norm, gain=.75):
    if rule == "constant":
        return torch.full_like(previous_norm, gain)
    if rule == "age":
        return gain * 0.8 ** ((age - 1).clamp_min(0).float())
    if rule == "stale":
        return gain * (age <= 3).float()
    if rule == "scale":
        ratio = y.norm(dim=1) / previous_norm.clamp_min(1.e-24)
        return gain * ratio.clamp(max=1.)
    raise ValueError(rule)


def encode_sketch(residual):
    """One signed mean per 64 channels, shared FP16 scale for 32 signed bytes."""
    means = residual.reshape(len(residual), -1, 64).mean(-1)
    scales = (means.abs().amax(-1, keepdim=True) / 127).half()
    safe = scales.float().masked_fill(scales == 0, 1.)
    return (means / safe).round().clamp_(-127, 127).to(torch.int8), scales


def decode_sketch(codes, scales):
    return (codes.float() * scales.float()).repeat_interleave(64, dim=-1)

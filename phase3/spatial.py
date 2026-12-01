"""Sender-local one-flip spatial encoder. Every chosen code belongs to the base alphabet."""
import torch


def shape_codes(target, nearest, alternative, direction, group=32, penalty=4.0):
    """Return a flip mask decreasing a block-diagonal rank-one quadratic.

    Inputs use wire coordinates. Only the encoder needs the direction. A coordinate
    with no alternative may repeat its nearest value. Equal-cost moves are skipped.
    """
    if target.shape != nearest.shape or target.shape != alternative.shape or target.ndim != 2:
        raise ValueError("target, nearest and alternative must be aligned message matrices")
    if direction.shape != target.shape[1:] or target.shape[1] % group or penalty < 0:
        raise ValueError("incompatible direction, group size or penalty")
    u = direction.float().reshape(-1, group)
    u = torch.nn.functional.normalize(u, dim=-1)
    error = (nearest - target).reshape(-1, *u.shape)
    step = (alternative - nearest).reshape_as(error)
    projection = (error * u).sum(-1, keepdim=True)
    projected_step = step * u
    cost = step * (2 * error + step) + penalty * projected_step * (2 * projection + projected_step)
    value, idx = cost.min(-1, keepdim=True)
    mask = torch.zeros_like(cost, dtype=torch.bool)
    mask.scatter_(-1, idx, value < 0)
    return mask.reshape_as(target)


def adjacent_levels(target, near, code, scale, zero, limit):
    """Second closest valid affine level, including decision ties and clipped endpoints."""
    positive = ((target > near) | (code == 0)) & (code < limit)
    alternate = code + torch.where(positive, 1, -1)
    return (alternate - zero) * scale


def gate_direction(weight):
    """Principal right direction of centered router logits in residual coordinates."""
    w = weight.detach().float()
    w = w - w.mean(0)
    _, vectors = torch.linalg.eigh(w @ w.T)
    v = vectors[:, -1]
    return torch.nn.functional.normalize(v @ w, dim=0), v


def fit_direction(grad):
    """Dominant uncentered covariance direction of development-only pulled-back probes."""
    x = grad.reshape(-1, grad.shape[-1]).float()
    _, vec = torch.linalg.eigh(x @ x.T)
    return torch.nn.functional.normalize(vec[:, -1] @ x, dim=0)


def static_direction(layer):
    """Read only the next 64x2048 router from the pinned mmap cache; call once per layer."""
    import json
    import os
    from pathlib import Path
    from safetensors import safe_open

    if not 0 <= layer <= 15:
        raise ValueError("invalid OLMoE layer")
    if layer == 15:
        return torch.zeros(2048)
    cache = Path(os.environ.get("RECT_CACHE",Path.home()/"Library/Caches/errorledger-olmoe"))
    name = f"model.layers.{layer + 1}.mlp.gate.weight"
    index = json.loads((cache/"model.safetensors.index.json").read_text())
    with safe_open(cache/index["weight_map"][name],framework="pt") as shard:
        w = shard.get_tensor(name)
    return gate_direction(w)[0]

"""Instrument the eager Transformers 4.48.1 OLMoE expert-to-token return."""
from contextlib import contextmanager
from types import MethodType
from time import perf_counter

import torch
from torch.nn import functional as F


def route(block, logits, dtype):
    weights, ids = F.softmax(logits, dim=1, dtype=torch.float32).topk(block.top_k, dim=-1)
    if block.norm_topk_prob:
        weights = weights / weights.sum(-1, keepdim=True)
    return weights.to(dtype), ids


def quantize(messages, bits):
    """Simulated symmetric integers, 32-channel groups, one FP32 scale per group."""
    groups = messages.reshape(len(messages), -1, 32)
    limit = (1 << (bits - 1)) - 1
    scale = groups.abs().amax(dim=-1, keepdim=True) / limit
    scale.masked_fill_(scale == 0, 1)
    return ((groups / scale).round().clamp_(-limit, limit) * scale).reshape_as(messages)


class ForwardState:
    """Owned by exactly one model call. Leading token index includes the batch row."""
    def __init__(self, mode, ranks=0, bits=0):
        self.mode, self.ranks, self.bits = mode, ranks, bits
        self.ids, self.gates = [], []
        self.ledger = self.seen = None
        self.messages = self.revisits = 0
        self.local_messages = 0
        self.ledger_seconds = 0.0
        self.group_checks = []

    def record(self, weights, ids):
        self.ids.append(ids.cpu().to(torch.uint8))
        self.gates.append(weights.float().cpu())

    def combine(self, values, ids, n_experts):
        # CPU emulation avoids device-specific scatter reductions in the wire model.
        # values[t, slot] has already been gate-weighted in the model's native dtype.
        tokens, _, width = values.shape
        senders = ids.long() // (n_experts // self.ranks)
        token = torch.arange(tokens)[:, None]
        keys = token * self.ranks + senders
        active, inverse = keys.flatten().unique(sorted=True, return_inverse=True)
        grouped = torch.zeros(len(active), width, dtype=torch.float32)
        grouped.index_add_(0, inverse, values.flatten(0, 1).float())
        # Same sender-side BF16 rounding in every wire format, including local groups.
        grouped = grouped.bfloat16().float()
        rows = active // self.ranks
        remote = active % self.ranks != rows % self.ranks
        pairs = active[remote]
        if self.seen is None:
            self.seen = torch.zeros(tokens*self.ranks, dtype=torch.bool)
        self.revisits += self.seen[pairs].sum().item()
        self.seen[pairs] = True
        self.messages += len(pairs)
        self.local_messages += len(active) - len(pairs)
        if self.bits and len(pairs):
            msg = grouped[remote]
            if self.mode == "ledger":
                t = perf_counter()
                if self.ledger is None:
                    self.ledger = torch.zeros(tokens*self.ranks, width, dtype=torch.float32)
                msg = msg + self.ledger[pairs]
                self.ledger_seconds += perf_counter() - t
            decoded = quantize(msg, self.bits)
            if self.mode == "ledger":
                t = perf_counter()
                self.ledger[pairs] = msg - decoded
                self.ledger_seconds += perf_counter() - t
            grouped[remote] = decoded
        output = torch.zeros(tokens, width, dtype=torch.float32)
        return output.index_add_(0, rows, grouped).bfloat16()


def expert_forward(block, x, state):
    batch, length, width = x.shape
    flat = x.reshape(-1, width)
    logits = block.gate(flat)
    weights, ids = route(block, logits, x.dtype)
    state.record(weights, ids)
    # Match the reference's slot-major order within each expert's mini-batch.
    # Compute index lists on the host once, avoiding a GPU nonzero sync per expert.
    selected = ids.T.contiguous().cpu()
    exact = state.mode == "off"
    if exact:
        summed = torch.zeros_like(flat)
    else:
        weighted = torch.empty((*ids.shape, width), dtype=x.dtype, device=x.device)
    for expert, layer in enumerate(block.experts):
        slot, row = torch.where(selected == expert)
        if not len(row):
            continue
        slot, row = slot.to(x.device), row.to(x.device)
        y = layer(flat[row]) * weights[row, slot, None]
        if exact:
            summed.index_add_(0, row, y)
        else:
            weighted[row, slot] = y
    if not exact:
        values = weighted.cpu()
        combined = state.combine(values, selected.T, block.num_experts)
        if state.mode == "grouped":
            # Upstream on this very layer input, even after earlier layers diverged.
            native = type(block).forward(block, x)[0].reshape_as(combined).cpu()
            diff = (combined.float() - native.float()).abs()
            # BF16 unit roundoff; k native adds plus two group/cast roundings.
            # gamma_(k+2) also covers FP32 summation of these eight BF16 operands.
            u = torch.finfo(torch.bfloat16).eps / 2
            nu = (block.top_k + 2) * u
            bound = (nu / (1 - nu)) * values.float().abs().sum(1)
            if not torch.all(diff <= bound):
                raise AssertionError("Grouped BF16 exceeds the same-input rounding bound")
            frac = (diff / bound.clamp_min(torch.finfo(bound.dtype).tiny)).max()
            state.group_checks.append(dict(max_bound_fraction=frac.item(),
                                           max_abs=diff.max().item(), rmse=diff.square().mean().sqrt().item()))
        summed = combined.to(x.device)
    return summed.reshape(batch, length, width), logits


@contextmanager
def instrument(model, state):
    hooks, patched = [], []
    try:
        for layer in model.model.layers:
            block = layer.mlp
            if state.mode == "native":
                def capture(block, args, out):
                    state.record(*route(block, out[1], out[0].dtype))
                hooks.append(block.register_forward_hook(capture))
            else:
                if state.mode != "off" and block.num_experts % state.ranks:
                    raise ValueError("Expert count must be divisible by the rank count")
                patched.append((block, block.forward))
                block.forward = MethodType(lambda b, x: expert_forward(b, x, state), block)
        yield
    finally:
        for handle in hooks:
            handle.remove()
        for block, forward in patched:
            block.forward = forward

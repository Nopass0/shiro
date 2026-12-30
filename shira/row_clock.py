"""Row-local optimization of rarely activated projections, including sparse COO.

Each active row has its own clock. The current energy sets the memory of
the *direction*. Varying decay requires tracking its true normalization.
"""

from __future__ import annotations

import math

import torch
from torch.optim import Optimizer


def collect_rows(g):
    """Return coalesced *nonzero* rows. Include cancellations before the norm."""
    if g.layout != torch.sparse_coo or g.ndim != 2 or g.sparse_dim() != 1:
        raise ValueError("expected an embedding gradient with one sparse dimension")
    if g.is_coalesced():
        keys, rows = g.indices()[0], g.values().float()
    else:
        keys, inverse = torch.unique(g._indices()[0], sorted=True, return_inverse=True)
        rows = torch.zeros(
            (len(keys), g.shape[1]), device=g.device, dtype=torch.float32
        )
        rows.index_add_(0, inverse, g._values().float())
    live = rows.ne(0).any(-1)
    return keys[live], rows[live]


def clip_rows(params, limit):
    """Compute the L2 clip once on the summed gradients, including shared rows."""
    if not math.isfinite(limit) or limit <= 0:
        raise ValueError("invalid clipping threshold")
    gradients = []
    for p in params:
        g = p.grad
        if g is None:
            continue
        if g.is_sparse:
            k, v = collect_rows(g)
            p.grad = torch.sparse_coo_tensor(
                k[None], v.to(g.dtype), g.size(), device=g.device, is_coalesced=True
            )
            g = p.grad.values()
        gradients.append(g)
    if not gradients:
        return 0.0
    norm = torch.linalg.vector_norm(torch.stack(torch._foreach_norm(gradients)))
    if not torch.isfinite(norm):
        raise ValueError("nonfinite gradients")
    torch._foreach_mul_(gradients, (limit / (norm + 1e-6)).clamp_max_(1.0))
    return float(norm)


def direction(g, old, mass, rms, age, *, b1, b2, response, align, eps, cap):
    """Compute an energy-adaptive, bounded first-order update in float32."""
    energy = g.square().mean(-1, keepdim=True)
    count = age + 1
    v = rms.lerp(energy, 1.0 - b2)
    # Smooth the scale by the row's own event clock, not the training step.
    level = v / (1 - torch.pow(b2, count.float()))
    u = g / (level.sqrt() + eps)
    ratio = (energy / (level + eps * eps)).clamp(max=16.0)
    # Exceeding the ongoing energy can only shorten, never lengthen, the memory.
    gain = ((1.0 - b1) * (1.0 + response * (ratio - 1.0).clamp_min_(0.0))).clamp_max_(
        1.0
    )
    m = old.lerp(u, gain)
    z = mass + (1.0 - mass) * gain
    d = m / z.clamp_min(1.0e-20)
    if align:
        # Orthogonal projection onto a half space. Correct only the working
        # displacement, never the running statistic.
        u2 = u.square().sum(-1, keepdim=True)
        d = (
            d
            + (
                align - (u * d).sum(-1, keepdim=True) / u2.clamp_min(1.0e-25)
            ).clamp_min_(0.0)
            * u
        )
    d.mul_(cap / d.square().mean(-1, keepdim=True).sqrt().clamp_min_(cap))
    return d, m, z, v, count


class RowClock(Optimizer):
    """Row energy, history and a true accumulated weight for each firing row.

    The gradient of an embedding can be sparse. Dense tensors of any rank
    use the first axis for rows (one row for a bias vector).
    """

    def __init__(
        self,
        params,
        lr=0.0035,
        betas=(0.9, 0.99),
        response=0.12,
        align=0.0,
        eps=1.0e-8,
        cap=1.5,
        packing="bf16",
    ):
        b1, b2 = betas
        if not (
            0 < lr
            and 0 <= b1 < 1
            and 0 <= b2 < 1
            and 0 < eps
            and 0 < cap
            and 0 <= align <= 1
            and 0 <= response
            and packing in {"bf16", "int8", "float"}
            and all(map(math.isfinite, (lr, b1, b2, eps, cap, response, align)))
        ):
            raise ValueError("invalid RowClock settings")
        super().__init__(
            params,
            {
                "lr": lr,
                "b1": b1,
                "b2": b2,
                "eps": eps,
                "cap": cap,
                "response": response,
                "align": align,
                "packing": packing,
            },
        )

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            packing = group["packing"]
            options = {
                k: group[k] for k in ("b1", "b2", "eps", "cap", "response", "align")
            }
            for p in group["params"]:
                g = p.grad
                if g is None:
                    continue
                if not p.is_contiguous() or not p.is_floating_point() or not p.numel():
                    raise ValueError("expected a nonempty contiguous real parameter")
                w = p.view(p.shape[0] if p.ndim >= 2 else 1, -1)
                if g.is_sparse:
                    keys, active = collect_rows(g)
                else:
                    rows = g.detach().reshape(w.shape).float()
                    keys = rows.ne(0.0).any(-1).nonzero(as_tuple=True)[0]
                    active = rows.index_select(0, keys)
                if not len(keys):
                    continue
                st = self.state[p]
                if not st:
                    scalar = (w.shape[0], 1)
                    dtype = {
                        "int8": torch.int8,
                        "bf16": torch.bfloat16,
                        "float": torch.float32,
                    }[packing]
                    st["m"] = active.new_zeros(w.shape, dtype=dtype)
                    st["v"] = active.new_zeros(scalar)
                    st["z"] = active.new_zeros(scalar)
                    st["age"] = active.new_zeros(scalar, dtype=torch.int32)
                    if packing == "int8":
                        st["scale"] = active.new_zeros(scalar)
                m = st["m"].index_select(0, keys).float()
                if packing == "int8":
                    m.mul_(st["scale"].index_select(0, keys))
                z, v, n = (st[k].index_select(0, keys) for k in ("z", "v", "age"))
                d, m, z, v, n = direction(active, m, z, v, n, **options)
                for name, new in (("age", n), ("v", v), ("z", z)):
                    st[name].index_copy_(0, keys, new)
                if packing == "int8":
                    scale = m.abs().amax(-1, keepdim=True).clamp_min_(1.0e-30) / 127.0
                    st["scale"].index_copy_(0, keys, scale)
                    m = m.div_(scale).round_().clamp_(-127, 127)
                st["m"].index_copy_(0, keys, m.to(st["m"].dtype))
                w.index_add_(0, keys, d.to(w.dtype), alpha=-group["lr"])
        return loss

    def load_state_dict(self, state_dict):
        # Optimizer.load_state_dict would otherwise cast ages and signed codes
        # through the parameter's dtype, destroying long counters on resume.
        super().load_state_dict(state_dict)
        for group, saved in zip(
            self.param_groups, state_dict["param_groups"], strict=True
        ):
            for p, k in zip(group["params"], saved["params"], strict=True):
                if k in state_dict["state"]:
                    self.state[p] = {
                        name: value.to(p.device).clone()
                        for name, value in state_dict["state"][k].items()
                    }

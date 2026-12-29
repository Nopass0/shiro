"""Factored preconditioning with a per-row projected, quantized momentum buffer."""

from __future__ import annotations
import torch
from torch.optim import Optimizer


def project(g, a, m, floor=0.18, eps=1e-20):
    """Restore a minimum current-gradient contribution, per output channel."""
    ga = (g * a).sum(-1, keepdim=True)
    gm = (g * m).sum(-1, keepdim=True)
    # Hold a silent row still. A stored direction alone cannot wake an expert.
    delta = torch.where(ga > eps, (floor - gm / ga.clamp_min(eps)).clamp(min=0), 0.0)
    return torch.where(ga > eps, m + delta * a, 0.0)


class ShiraStep(Optimizer):
    """Use fp32 row/column second moments and a bf16 first moment.
    Norm bound applies to the actual step before decoupled weight decay.
    """

    def __init__(
        self,
        params,
        lr=0.003,
        betas=(0.87, 0.975),
        floor=0.18,
        eps=1e-8,
        weight_decay=0.0,
        cap=1.5,
        project_step=True,
    ):
        if not (
            0 < lr
            and 0 < floor <= 1
            and 0 < cap
            and 0 < eps
            and 0 <= weight_decay < 1 / lr
            and all(0 <= b < 1 for b in betas)
        ):
            raise ValueError("invalid ShiraStep parameters")
        super().__init__(
            params,
            dict(
                lr=lr,
                betas=betas,
                floor=floor,
                eps=eps,
                weight_decay=weight_decay,
                cap=cap,
                project_step=project_step,
            ),
        )

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            b1, b2 = group["betas"]
            lr = group["lr"]
            eps = group["eps"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                if p.grad.is_sparse:
                    raise ValueError("Use dense batched gradients")
                g = (
                    p.grad.detach()
                    .float()
                    .reshape(p.shape[0] if p.ndim >= 2 else 1, -1)
                )
                s = self.state[p]
                if not s:
                    s.update(
                        t=0,
                        m=torch.zeros_like(g, dtype=torch.bfloat16),
                        row=torch.zeros(g.shape[0], 1, device=p.device),
                        col=torch.zeros(1, g.shape[1], device=p.device),
                    )
                s["t"] += 1
                gg = g.square()
                row = s["row"].lerp_(gg.mean(1, True), 1 - b2)
                col = s["col"].lerp_(gg.mean(0, True), 1 - b2)
                # Factored approximation with EMA bias correction. Exact for one row.
                var = (row * col) / (row.mean().clamp_min(1e-30) * (1 - b2 ** s["t"]))
                a = (g / (var.sqrt() + eps)).clamp_(-4.0, 4.0)
                m = s["m"].float().lerp_(a, 1 - b1)
                s["m"].copy_(m)
                m.div_(1 - b1 ** s["t"])
                d = project(g, a, m, group["floor"]) if group["project_step"] else m
                d.mul_(
                    group["cap"]
                    / d.square().mean(1, True).sqrt().clamp_min(group["cap"])
                )
                if group["weight_decay"]:
                    p.mul_(1 - lr * group["weight_decay"])
                p.add_(d.reshape(p.shape), alpha=-lr)
        return loss

    def load_state_dict(self, state_dict):
        super().load_state_dict(state_dict)
        for s in self.state.values():
            s["m"] = s["m"].bfloat16()
            s["row"] = s["row"].float()
            s["col"] = s["col"].float()


def optimizer(name, params, lr):
    if name == "shira":
        return ShiraStep(params, lr=lr)
    if name == "unprojected":
        return ShiraStep(params, lr=lr, project_step=False)
    if name == "adamw":
        return torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    if name == "sgd":
        return torch.optim.SGD(params, lr=lr, momentum=0.9)
    if name == "adafactor":
        return torch.optim.Adafactor(params, lr=lr)
    raise ValueError(name)


def state_bytes(opt):
    return sum(
        v.numel() * v.element_size()
        for s in opt.state.values()
        for v in s.values()
        if torch.is_tensor(v)
    )

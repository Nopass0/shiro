"""Native training-only alternative with one CPU kernel per weight tensor."""

from __future__ import annotations

import ctypes as ct
import itertools
from pathlib import Path

import torch

from shira.row_clock import RowClock, collect_rows


class NativeClock(RowClock):
    def __init__(self, params, *, library, **kwargs):
        super().__init__(params, **kwargs)
        self.kernel = ct.CDLL(str(Path(library).resolve(strict=True))).update_clock
        self.kernel.argtypes = [ct.c_size_t] * 3 + [ct.c_void_p] * 8 + [ct.c_float] * 7
        self.kernel.restype = ct.c_int

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            if group["packing"] != "int8":
                raise ValueError("the native experimental kernel uses only int8")
            options = [
                group[k] for k in ("lr", "b1", "b2", "response", "align", "eps", "cap")
            ]
            for p in group["params"]:
                g = p.grad
                if g is None:
                    continue
                if not (
                    p.is_contiguous()
                    and p.dtype == torch.float32
                    and p.numel()
                    and p.device.type == "cpu"
                    and not p.is_neg()
                    and not p.is_conj()
                ):
                    raise ValueError("expected contiguous CPU f32 parameter")
                w = p.view(p.shape[0] if p.ndim >= 2 else 1, -1)
                if g.is_sparse:
                    if g.is_coalesced() and g.sparse_dim() == 1 and g.ndim == 2:
                        keys, active = (
                            g.indices()[0].contiguous(),
                            g.values().contiguous(),
                        )
                    else:
                        keys, active = collect_rows(g)
                    if (
                        keys.dtype != torch.int64
                        or keys.device.type != "cpu"
                        or not keys.is_contiguous()
                    ):
                        raise ValueError("invalid embedding row index")
                    start = keys.data_ptr()
                else:
                    active = g.detach().reshape(w.shape).contiguous()
                    start = None
                if not len(active):
                    continue
                if not (
                    active.ndim == 2
                    and active.shape[1] == w.shape[1]
                    and active.is_contiguous()
                    and not active.is_neg()
                    and active.device.type == "cpu"
                    and active.dtype == p.dtype
                ):
                    raise ValueError("invalid gradient buffer")
                st = self.state[p]
                rows, n = w.shape
                specs = {
                    "m": (torch.int8, (rows, n)),
                    "scale": (torch.float32, (rows, 1)),
                    "v": (torch.float32, (rows, 1)),
                    "z": (torch.float32, (rows, 1)),
                    "age": (torch.int32, (rows, 1)),
                }
                if not st:
                    for name, (kind, shape) in specs.items():
                        st[name] = torch.zeros(shape, dtype=kind, device="cpu")
                buffers = [active, w]
                for name, (kind, shape) in specs.items():
                    v = st[name]
                    if not (
                        v.device.type == "cpu"
                        and v.dtype == kind
                        and v.is_contiguous()
                        and v.shape == shape
                        and not v.is_neg()
                    ):
                        raise ValueError("invalid clock state")
                    buffers.append(v)
                ptrs = [b.data_ptr() for b in buffers]
                ranges = [
                    (p, p + b.numel() * b.element_size())
                    for p, b in zip(ptrs, buffers, strict=True)
                ]
                if start is not None:
                    ranges.append((start, start + 8 * len(active)))
                ranges.sort()
                if any(x[1] > y[0] for x, y in itertools.pairwise(ranges)):
                    raise ValueError("overlapping clock buffers")
                code = self.kernel(len(active), rows, n, start, *ptrs, *options)
                if code:
                    raise ValueError(f"invalid row update {code}")
                torch.autograd.graph.increment_version(p)
        return loss

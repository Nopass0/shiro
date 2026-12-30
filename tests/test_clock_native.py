from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
from bench.clock_native import NativeClock
from shira.row_clock import RowClock


@pytest.fixture(scope="module")
def library(tmp_path_factory):
    compiler = shutil.which("rustc")
    if not compiler:
        pytest.skip("rustc is required to compare the optional Rust training kernel")
    suffix = (
        ".dll" if os.name == "nt" else ".dylib" if sys.platform == "darwin" else ".so"
    )
    path = tmp_path_factory.mktemp("kernel") / ("clock" + suffix)
    subprocess.run(
        [
            compiler,
            "--edition",
            "2021",
            "--crate-type",
            "cdylib",
            "-O",
            str(Path(__file__).resolve().parents[1] / "bench/clock_kernel.rs"),
            "-o",
            str(path),
        ],
        check=True,
    )
    return path


@pytest.mark.parametrize("shape", [(1,), (4, 3), (9, 1), (71, 64), (15, 79), (9, 5, 4)])
@pytest.mark.parametrize("align", [0.0, 0.22])
def test_native_clock_matches_float32_reference_for_one_update(library, shape, align):
    rng = torch.Generator().manual_seed(516028)
    a, b = [torch.nn.Parameter(torch.zeros(shape)) for _ in range(2)]
    opts = {
        "packing": "int8",
        "align": align,
        "lr": 0.004,
        "response": 0.2,
        "cap": 0.75,
    }
    ref = RowClock([a], **opts)
    fast = NativeClock([b], library=library, **opts)
    for i in range(25):
        # Compare implementations on identical states. Near quantizer ties a
        # long uncorrected run can differ by a code, and later diverge.
        b.data.copy_(a.data)
        if i:
            fast.load_state_dict(ref.state_dict())
        g = torch.randn(shape, generator=rng)
        if len(shape) == 2 and i > 0:
            g[i % shape[0]] = 0.0
            if i % 2:
                g = g.to_sparse(1)
        a.grad = b.grad = g
        ref.step()
        fast.step()
        torch.testing.assert_close(a, b, rtol=1e-6, atol=1e-7)
        assert torch.equal(ref.state[a]["age"], fast.state[b]["age"])
        assert (
            ref.state[a]["m"].short() - fast.state[b]["m"].short()
        ).abs().max().item() <= 1
        for name in ("z", "v", "scale"):
            torch.testing.assert_close(
                ref.state[a][name], fast.state[b][name], rtol=3e-5, atol=2e-7
            )


def test_no_stale_or_overlapping_native_storage(library):
    a = torch.nn.Parameter(torch.zeros((12, 5)))
    opt = NativeClock([a], packing="int8", library=library)
    a.grad = torch.linspace(0.0, 2.0, 60).reshape(12, 5)
    opt.step()
    state = opt.state[a]
    state["v"] = state["z"]
    with pytest.raises(ValueError, match="overlap"):
        opt.step()
    state["v"] = torch.ones((2, 1))
    with pytest.raises(ValueError, match="state"):
        opt.step()

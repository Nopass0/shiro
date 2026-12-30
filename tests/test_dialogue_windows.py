"""The pinned Windows b13702 AMX DLL must not use its extra buffers."""

from types import SimpleNamespace

import pytest

from bench.llama_lifetime import isolated
from shira import llama


def test_amx_only_on_windows_and_exact_dll(monkeypatch):
    seen = []

    class Module:
        def __call__(self, name):
            seen.append(name)
            return 10 if "sapphirerapids" in name else None

    kernel = SimpleNamespace(GetModuleHandleW=Module())
    monkeypatch.setattr(llama.ct, "WinDLL", lambda *a, **kw: kernel, raising=False)
    monkeypatch.setattr(llama.sys, "platform", "linux")
    assert not llama.windows_amx_loaded() and not seen
    monkeypatch.setattr(llama.sys, "platform", "win32")
    assert llama.windows_amx_loaded() and seen == ["ggml-cpu-sapphirerapids.dll"]


@pytest.mark.parametrize("amx", [False, True])
def test_only_legacy_amx_disables_extra_buffers(tmp_path, monkeypatch, amx):
    (tmp_path / "base.gguf").touch()
    seen = []
    api = SimpleNamespace(
        llama_model_default_params=lambda: SimpleNamespace(use_extra_bufts=True),
        _shira=(None, None),
        llama_model_load_from_file=lambda path, mp: seen.append(mp),
    )
    monkeypatch.setattr(llama, "api", lambda _: api)
    monkeypatch.setattr(llama, "windows_amx_loaded", lambda: amx)
    with pytest.raises(RuntimeError, match="open GGUF"):
        llama.Controller(tmp_path, backend="cpu", model="base.gguf")
    assert seen[0].use_extra_bufts is (not amx)
    assert seen[0].load_mode == 1


def test_independent_windows_conditions_are_distinct(tmp_path):
    dll = tmp_path / "llama"
    dll.mkdir()
    for name in (
        "ggml-cpu-sapphirerapids",
        "ggml-cpu-zen4",
        "ggml-cpu-haswell",
        "ggml-cpu-x64",
        "llama",
    ):
        (dll / (name + ".dll")).touch()
    for mode, expected in {"no-spr": 4, "no-avx512": 3, "x64": 2}.items():
        isolated(mode, tmp_path, tmp_path / mode)
        names = list((tmp_path / mode).iterdir())
        assert len(names) == expected
        assert all("sapphirerapids" not in p.name for p in names)

"""Self-contained offline portable packaging tests. No real executable is run."""

from __future__ import annotations

import ast
import json
import os
import runpy
import stat
import struct
import wave
import zipfile
from pathlib import Path

import pytest

from scripts import package_windows as pack


def put(name, data=b"example"):
    path = Path(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def bundle(name, entries):
    dest = Path(name)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(dest, "w") as z:
        for path, data in entries.items():
            z.writestr(path, data)
    return dest


@pytest.fixture()
def project(tmp_path, monkeypatch):
    """A small project backed by independent dummy archives and weights."""
    monkeypatch.chdir(tmp_path)
    exe = bytearray(96)
    exe[:2] = b"MZ"
    exe[60:64] = (64).to_bytes(4, "little")
    exe[64:70] = b"PE\0\0\x64\x86"
    exe[88:90] = b"\x0b\x02"
    put("gui.exe", exe)
    put("models/licenses/Office-Inflect-CC-BY-SA-3.0.txt", b"OpenCorpora attribution")
    put("models/licenses/Office-Order-CC-BY-SA-4.0.txt", b"UD Russian GSD attribution")
    put("data/dialogue.tsv", b"greet\tnormal\thi\tHello\n")
    put("shira/__init__.py", b"")
    put("shira/audio_worker.py", b"import numpy\n")
    put("shira/worker.py", b"from .util import support\n")
    put(
        "shira/util.py",
        b"def support():\n    from .late import value\n    return value\n",
    )
    put("shira/late.py", b"value=1\n")
    put("shira/train_test.py", b"import torch\n")
    put("assets/fonts/OFL-Noto.txt")
    put("SOURCES.md")
    put("assets/voice/lines.json", b'{"hello":"Hello"}')
    with wave.open("assets/voice/hello.wav", "wb") as w:
        w.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
        w.writeframes(b"\x01\x00" * 240)
    monkeypatch.setattr(pack, "GESTURES", ("hello",))
    for name in (
        "assets/voice/unreviewed.wav",
        "assets/voice/personal.txt",
        "data/raw/recording.wav",
        "shira/preferences.json",
        ".env",
        ".local/models/unused.onnx",
        "models/private.safetensors",
        "models/nano.npz",
        "models/train.log",
        "models/debug.npz",
        "runs/timbre/sample.wav",
    ):
        put(name, b"private")
    put(".local/models/say.onnx", b"old")
    base = put(".local/models/tone.onnx", b"a" * (1 << 20))
    voice = put("runs/timbre/say.onnx", b"best")
    monkeypatch.setattr(pack, "BASE", {"tone.onnx": pack.digest(base)})
    monkeypatch.setattr(pack, "TIMBRE", {"say.onnx": pack.digest(voice)})
    monkeypatch.setattr(pack, "MODELS", ["router.npz"])
    put("models/router.npz")
    py = bundle("wheels/python.zip", {"python.exe": exe, "python312._pth": b"old"})
    whl = bundle(
        "wheels/core.whl",
        {
            "numpy/__init__.py": b"",
            "numpy/tests/test_x.py": b"private",
            "numpy/LICENSE.md": b"license",
            "numpy/_core/x.pyd": b"library",
            "numpy/_core/_umath_tests.cp312.pyd": b"excluded",
            "numpy-1.dist-info/WHEEL": b"metadata",
            "unrelated.whl": b"",
            "onnxruntime/ThirdPartyNotices.txt": b"notices",
            "onnxruntime/datasets/example.onnx": b"excluded",
        },
    )
    monkeypatch.setattr(pack, "RUNTIME", {p.name: pack.digest(p) for p in (py, whl)})
    gg = Path(".local/gguf")
    library = bundle(
        gg / pack.ENGINE,
        {
            "ggml-cpu-x64.dll": b"dll",
            "ggml-cpu-sapphirerapids.dll": b"excluded",
            "ggml-cpu-haswell.dll": b"dll",
            "ggml-rpc.dll": b"excluded",
            "llama.dll": b"dll",
            "llama-server.exe": b"excluded",
            "LICENSE-LLVM-OpenMP": b"notice",
        },
    )
    mit = put(gg / "llama/LICENSE")
    model = put(gg / pack.GGUF, b"GGUF" + bytes(64))
    monkeypatch.setattr(pack, "GGUF_SHA", pack.digest(model))
    monkeypatch.setattr(pack, "ENGINE_SHA", pack.digest(library))
    monkeypatch.setattr(pack, "MIT_SHA", pack.digest(mit))
    monkeypatch.setattr(
        pack, "rust_licenses", lambda pkg: pkg.write("licenses/Rust.txt", b"fixture")
    )
    monkeypatch.setattr(
        pack,
        "model_licenses",
        lambda pkg: pkg.write("licenses/Models-NOTICE.txt", b"fixture"),
    )
    return {"exe": Path("gui.exe"), "wheels": Path("wheels")}


def test_private_files_excluded_and_speech_source_selected(project):
    root = Path("Shiro")
    put("models/drag.onnx", b"puzzle detector")
    sha = pack.build(root, **project)
    assert pack.verify(root, sha) == sha
    assert (root / "licenses/Office-Inflect-CC-BY-SA-3.0.txt").read_bytes() == b"OpenCorpora attribution"
    assert (root / "licenses/Office-Order-CC-BY-SA-4.0.txt").read_bytes() == b"UD Russian GSD attribution"
    assert (root / "models/drag.onnx").read_bytes() == b"puzzle detector"
    assert not (root / "models/nano.npz").exists()
    assert (root / "runtime/python312._pth").read_bytes() == pack.PTH
    assert (root / "base/say.onnx").read_bytes() == b"best"
    assert (root / "shira/late.py").is_file()
    assert (root / "gguf/llama/ggml-cpu-x64.dll").is_file()
    assert (root / "gguf/llama/ggml-cpu-haswell.dll").is_file()
    assert not (root / "gguf/llama/ggml-cpu-sapphirerapids.dll").exists()
    assert (root / "runtime/numpy/LICENSE.md").is_file()
    assert (root / "runtime/onnxruntime/ThirdPartyNotices.txt").is_file()
    assert (root / "gguf" / pack.GGUF).is_file()
    assert not (root / "base/tone.onnx").samefile(".local/models/tone.onnx")
    names = pack.inventory(root)
    assert not any(
        "tests" in n or "unreviewed" in n or "private" in n or "train_" in n
        for n in names
    )
    assert not any((root / n).read_bytes() in (b"private", b"excluded") for n in names)
    manifest = json.loads((root / pack.INPUTS).read_text())
    assert manifest["inputs_sha256"]["runs/timbre/say.onnx"] == pack.TIMBRE["say.onnx"]
    assert ".local/models/say.onnx" not in manifest["inputs_sha256"]
    assert str(Path.cwd()) not in str(manifest)


def test_repeatable_zip_and_lock(project):
    files = []
    for i in (1, 2):
        out = Path(f"out{i}")
        archive = Path(f"shiro-{i}.zip")
        lock = Path("out1", pack.INPUTS) if i == 2 else None
        tree = pack.build(out, archive=archive, locked=lock, **project)
        expected = Path(str(archive) + ".sha256").read_text().split()[0]
        assert pack.verify(archive, expected) == expected
        files.append((tree, expected))
        with zipfile.ZipFile(archive) as z:
            assert all(info.date_time == (1980, 1, 1, 0, 0, 0) for info in z.infolist())
            assert z.namelist() == sorted(z.namelist())
            assert z.read("Shiro/SHA256SUMS") == (out / pack.SUMS).read_bytes()
            z.extractall(Path("expanded") / str(i))
        assert pack.verify(Path("expanded") / str(i) / "Shiro", tree) == tree
        os.utime("gui.exe", (1451000000, 1451000000))
    assert files[0] == files[1]
    put("shira/late.py", b"value=42")
    with pytest.raises(ValueError, match="source lock"):
        pack.build(Path("out3"), locked=Path("out1", pack.INPUTS), **project)
    assert not Path("out3").exists()


def test_lite_upgrade_accepts_only_known_gguf(project):
    out = Path("lightweight")
    sha = pack.build(out, lite=True, **project)
    assert not list((out / "gguf").glob("*.gguf"))
    assert (out / "gguf/llama/llama.dll").exists()
    original = Path(".local/gguf") / pack.GGUF
    put(out / "gguf" / pack.GGUF, original.read_bytes())
    assert pack.verify(out, sha) == sha
    put(out / "gguf" / pack.GGUF, b"bad")
    with pytest.raises(ValueError, match="mismatch"):
        pack.verify(out, sha)


def test_hardlinks_are_explicit_and_confined_to_test_outputs(project):
    out = Path("runs/linked")
    original = Path(".local/models/tone.onnx")
    before = (pack.digest(original), original.stat().st_mtime_ns)
    pack.build(out, test_links=True, **project)
    assert (out / "base/tone.onnx").samefile(original)
    assert not (out / "Shiro.exe").samefile("gui.exe")
    assert not (out / "base/say.onnx").samefile("runs/timbre/say.onnx")
    assert before == (pack.digest(original), original.stat().st_mtime_ns)
    with pytest.raises(ValueError, match="test hardlinks"):
        pack.build(Path("outside"), test_links=True, **project)
    with pytest.raises(ValueError, match="test hardlinks"):
        pack.build(Path("runs/z"), test_links=True, archive=Path("x.zip"), **project)
    with pytest.raises(FileExistsError):
        pack.build(out, **project)


@pytest.mark.parametrize(
    "damaged",
    [
        "wheels/python.zip",
        "wheels/core.whl",
        ".local/models/tone.onnx",
        "runs/timbre/say.onnx",
        ".local/gguf/" + pack.GGUF,
    ],
)
def test_mismatched_source_never_publishes_a_partial_tree(project, damaged):
    put(damaged, b"bad")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        pack.build(Path("out"), **project)
    assert not Path("out").exists()
    assert not list(Path(".").glob(".shiro-build-*"))


def test_rejects_bad_target_hidden_extras_and_modified_zip(project):
    out = Path("tree")
    archive = Path("test.zip")
    expected = pack.build(out, archive=archive, **project)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        pack.verify(out, "0" * 64)
    put(out / ".extra", b"data")
    with pytest.raises(ValueError, match="mismatch"):
        pack.verify(out, expected)
    with zipfile.ZipFile(archive, "a") as f:
        f.writestr("Shiro/extra.txt", b"data")
    with pytest.raises(ValueError, match="mismatch"):
        pack.verify(archive)
    put("gui.exe", b"ELF")
    with pytest.raises(ValueError, match="PE32"):
        pack.check_exe(Path("gui.exe"))


@pytest.mark.parametrize(
    "name",
    [
        "../parent",
        "a/./x",
        "a//x",
        "C:/x",
        "c:x",
        "a\\x",
        "/abs",
        "nul.txt",
        "bin/Com2",
        "a.",
        "name ",
        "a\tx",
        "a/b:ads",
    ],
)
def test_invalid_windows_names(name):
    with pytest.raises(ValueError):
        pack.safe_name(name)


def test_archive_rejects_windows_aliases_and_symbolic_links(tmp_path):
    z = bundle(tmp_path / "dup.zip", {"x.py": b"", "X.py": b""})
    with pytest.raises(ValueError, match="duplicate"):
        pack.Package(tmp_path / "bad").archive(
            z, "archive", pack.digest(z), "runtime/", pack.wheel_file
        )
    z = tmp_path / "link.zip"
    info = zipfile.ZipInfo("symlink")
    info.create_system = 3
    info.external_attr = (stat.S_IFLNK | 0o777) << 16
    with zipfile.ZipFile(z, "w") as f:
        f.writestr(info, b"/unsafe")
    with pytest.raises(ValueError, match="symlink"):
        pack.Package(tmp_path / "bad2").archive(
            z, "archive", pack.digest(z), "runtime/", pack.wheel_file
        )


def test_runtime_projection_and_reachable_imports(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.chdir(root)
    out = tmp_path / "pack"
    pack.modules(pack.Package(out), None)
    modules = {f.stem for f in (out / "shira").glob("*.py")}
    assert {
        "audio_worker",
        "sound_tags",
        "worker",
        "acoustic",
        "dialogue",
        "draft_data",
        "corpus",
        "affect",
        "duplex",
        "window_lens",
        "window_ribbon",
        "window_ink",
        "window_stripe",
        "mel_release",
        "mel_stress",
        "mel",
        "mel_stream",
    } <= modules
    assert "mel_model" not in modules
    for name in ("mel", "mel_stream"):
        source = (out / "shira" / f"{name}.py").read_text("utf8")
        assert "torch" not in source and "mel_model" not in source
        compile(source, name, "exec")
    assert modules.isdisjoint(
        {"train_acoustic", "text_codec", "nano_train_model", "moss", "voice_measure"}
    )
    dialogue = runpy.run_path(str(out / "shira/corpus.py"))["dialogue"]
    assert len(list(dialogue())) == len(
        Path("data/dialogue.tsv").read_text("utf8").splitlines()
    )
    draft = runpy.run_path(str(out / "shira/draft_data.py"))
    assert draft["END"] == 248046 and "Широ" in draft["chat_prompt"]("Доброе утро")
    for f in (out / "shira").glob("*.py"):
        tree = ast.parse(f.read_bytes())
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                assert not any(n.name == "torch" for n in node.names)
            if isinstance(node, ast.ImportFrom):
                assert node.module != "torch"


def test_trainer_overwriting_runtime_is_detected(project):
    put("shira/late.py", b"import torch")
    with pytest.raises(ValueError, match="unexpected import in late"):
        pack.build(Path("bad"), **project)


def test_mel_runtime_keeps_only_graph_execution(tmp_path, monkeypatch):
    import numpy as np

    from shira import ocr, vocos

    paths = []

    class Session:
        def __init__(self, path, threads):
            paths.append(path.name)
            self.name = path.stem
            self.custom_metadata_map = {"residual": "1"}

        def get_modelmeta(self):
            return self

        def run(self, _outputs, args):
            if self.name == "text":
                n = args["ids"].shape[1]
                return np.ones((1, n, 8), np.float32), np.zeros((1, n), np.float32)
            if self.name == "prior":
                n = args["indices"].shape[1] // 2
                return np.ones((1, n, 8), np.float32), np.ones((1, n, 200), np.float32)
            assert self.name == "flow"
            return [np.zeros_like(args["state"])]

    monkeypatch.setattr(ocr, "session", Session)
    monkeypatch.setattr(vocos, "Vocoder", Session)
    source = Path("shira/mel.py").read_bytes()
    dst = tmp_path / "mel.py"
    dst.write_bytes(pack.runtime_python("mel", source))
    synth = runpy.run_path(str(dst))["Synth"]
    net = synth(tmp_path, steps=2, temperature=0)
    assert net.net is None and net.residual
    assert paths == ["vocos.onnx", "text.onnx", "prior.onnx", "flow.onnx"]
    mel = net.sentence("да.", "neutral", np.random.default_rng(42), lambda: False)
    assert mel.shape[1] == 100 and np.all(mel == 0)
    with pytest.raises(ValueError, match="requires ONNX"):
        synth(tmp_path, model="training.safetensors")


@pytest.fixture()
def nano(project, monkeypatch):
    folder = Path("runs/fast")
    for name in pack.NANO_CORE - {"tables.npz"}:
        put(folder / name)
    bundle(folder / "tables.npz", {n: b"table" for n in pack.NANO_TABLES})
    put(folder / "demo1.wav", b"not shipped")
    put("shira/codec.py", b"import numpy")
    put("shira/fast_nano.py", b"from .codec import Codec")
    put("shira/nano_cache.py", b"import numpy")
    sp = bundle(
        Path("wheels") / pack.SPM,
        {"sentencepiece/__init__.py": b"", "sentencepiece/module.pyd": b"fixture"},
    )
    monkeypatch.setitem(pack.RUNTIME, pack.SPM, pack.digest(sp))
    monkeypatch.setattr(
        pack, "NANO_PINS", {"codec16.onnx": pack.digest(folder / "codec16.onnx")}
    )
    monkeypatch.setattr(
        pack,
        "nano_licenses",
        lambda pkg, _: pkg.write("licenses/Nano-NOTICE.txt", b"fixture"),
    )
    return folder


def test_nano_opt_in_five_files_only(project, nano):
    out = Path("speech")
    sha = pack.build(out, nano=nano, **project)
    assert sha == pack.verify(out)
    assert {p.name for p in (out / "base/nano").iterdir()} == pack.NANO_CORE
    assert (out / "runtime/sentencepiece/module.pyd").is_file()
    assert (out / "shira/nano_cache.py").is_file()
    assert (out / "licenses/Nano-NOTICE.txt").is_file()
    assert not (out / "shira/moss.py").exists()
    assert not list(out.rglob("demo*.wav"))
    put(nano / "codec16.onnx", b"wrong")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        pack.build(Path("bad"), nano=nano, **project)


def test_install_nano_is_additive_and_verified(project, nano):
    root = Path("Shiro")
    original = pack.build(root, lite=True, **project)
    files = {p: pack.digest(p) for p in root.rglob("*") if p.is_file()}
    assert not (root / "runtime/sentencepiece").exists()
    with pytest.raises(ValueError, match="package SHA-256 mismatch"):
        pack.add_nano(root, nano, Path("wheels"), "a" * 64)
    combined = pack.add_nano(root, nano, Path("wheels"), original)
    assert all(pack.digest(p) == sha for p, sha in files.items())
    assert pack.verify(root, combined) == combined != original
    assert (root / "shira/codec.py").exists() and (root / "shira/fast_nano.py").exists()
    assert (root / "shira/nano_cache.py").is_file()
    with pytest.raises(ValueError, match="already installed"):
        pack.add_nano(root, nano, Path("wheels"))
    put(root / "base/nano/global.onnx", b"altered")
    with pytest.raises(ValueError, match="add-on SHA-256"):
        pack.verify(root)


def test_addon_install_aborts_without_replacing_base(project, nano, monkeypatch):
    root = Path("Shiro")
    original = pack.build(root, **project)
    replace = Path.replace

    def interrupted(src, dst):
        if dst == root / "base/nano/local.onnx":
            raise OSError("copy failure")
        return replace(src, dst)

    monkeypatch.setattr(Path, "replace", interrupted)
    with pytest.raises(OSError, match="copy failure"):
        pack.add_nano(root, nano, Path("wheels"))
    assert pack.verify(root, original) == original
    assert not (root / "base/nano").exists()


def test_nano_table_allowlist(project, nano):
    bundle(nano / "tables.npz", {"training_notes.txt": b"bad"})
    with pytest.raises(ValueError, match="table layout"):
        pack.nano_files(pack.Package(Path("pack")), nano)


@pytest.mark.parametrize(
    "name",
    [
        "debug.log",
        "audio.wav",
        "secret.key",
        "pytorch_model.bin",
        "moss_audio_tokenizer_encode.data",
        "sub/model.onnx",
        ".cache.bin",
    ],
)
def test_invalid_nano_sources_are_rejected(tmp_path, name):
    folder = tmp_path / "nano"
    put(folder / name)
    with pytest.raises(ValueError):
        pack.nano_files(pack.Package(tmp_path / "pack"), folder)


def test_vc_runtime_only_accepts_explicit_x64_crt(project):
    folder = Path("crt")
    data = bytearray(Path("gui.exe").read_bytes())
    data[86:88] = (0x2000).to_bytes(2, "little")
    put(folder / pack.MSVCP[0].upper(), data)
    with pytest.raises(ValueError, match="original Microsoft"):
        pack.build(Path("bad"), vc=folder, **project)
    for name in pack.MSVCP:
        put(folder / name.upper(), data + "Microsoft Corporation".encode("utf-16le"))
    put(folder / "unrelated.dll")
    out = Path("good")
    pack.build(out, vc=folder, **project)
    assert all((out / "runtime" / name).is_file() for name in pack.MSVCP)
    assert not (out / "runtime/unrelated.dll").exists()
    assert json.loads((out / pack.INPUTS).read_bytes())["app_local_msvcp"]


def test_relative_import_and_dynamic_entry_points(project):
    put("shira/util.py", b"from . import late\n")
    put("shira/episodes.py", b"import sqlite3\n")
    put("shira/colorvoice.py", b"import numpy\n")
    put("shira/mel_sampler.py", b"import numpy\n")
    root = Path("modules")
    pack.modules(pack.Package(root), None)
    assert all(
        (root / "shira" / (key + ".py")).exists()
        for key in ("late", "episodes", "colorvoice", "mel_sampler")
    )


def test_license_bytes_must_match_reviewed_source(tmp_path):
    pkg = pack.Package(tmp_path)
    with pytest.raises(ValueError, match="differs from upstream"):
        pack.license_file(pkg, "MIT.txt", "truncated", "0" * 64)
    assert not (tmp_path / "licenses").exists()


def test_offline_licenses_from_pinned_wheel(tmp_path):
    wheel = pack.WHEELS / next(n for n in pack.RUNTIME if n.startswith("opencv"))
    mit = Path(__file__).resolve().parents[1] / ".local/gguf/llama/LICENSE"
    if not (wheel.is_file() and mit.is_file()):
        pytest.skip("requires local Windows OpenCV archive and ggml license")
    pkg = pack.Package(tmp_path)
    pkg.copy(mit, "gguf/llama/LICENSE", key="ggml/LICENSE", expected=pack.MIT_SHA)
    pkg.archive(
        wheel,
        wheel.name,
        pack.RUNTIME[wheel.name],
        "runtime/",
        lambda name: name == "cv2/LICENSE-3RD-PARTY.txt",
    )
    pkg.sources["data/arc/1234abcd.json"] = "0" * 64
    pack.model_licenses(pkg)
    pack.nano_licenses(pkg, tmp_path / "runtime")
    where = tmp_path / "licenses"
    for name, credit in (
        ("Qwen3.5-2B", "Copyright 2026 Alibaba Cloud"),
        ("RUAccent", "Copyright 2026 Denis Petrov"),
        ("RuBERT", "sergeyzh"),
        ("Silero-VAD", "Copyright (c) 2020-present Silero Team"),
        ("MOSS-TTS-Nano", "Copyright 2026 OpenMOSS Team"),
        ("MOSS-Audio-Tokenizer", "Copyright 2025 OpenMOSS Team"),
    ):
        assert credit in (where / (name + "-LICENSE.txt")).read_text("utf8")
    assert "Apache License" in (where / "Apache-2.0.txt").read_text("utf8")
    assert "Copyright 2019 Francois Chollet." in (
        where / "ARC-AGI-LICENSE.txt"
    ).read_text("utf8")
    assert "RUAccent" in (where / "Models-NOTICE.txt").read_text("utf8")
    assert "codec16.onnx" in (where / "Nano-NOTICE.txt").read_text("utf8")


def test_optional_people_uses_runtime_sources_only(project, monkeypatch):
    put("shira/people.py", b"import ctypes\nimport cv2")
    files = {}
    for name in pack.PEOPLE_FILES:
        p = put(pack.PEOPLE_DIR / name, b"demo" + name.encode())
        files[name] = pack.digest(p)
    monkeypatch.setattr(pack, "PEOPLE_FILES", files)
    put(pack.PEOPLE_DIR / "identity.json", b"private")
    put("models/people/profile.npz", b"private")
    put("models/drag_seams.onnx", b"seams")
    put("models/arc.npz", b"arc")
    put("models/window_lens.onnx", b"lens")
    put("models/window_ink.onnx", b"ink")
    put("models/window_numbers.onnx", b"numbers")
    put("models/window_table.onnx", b"table")
    put("models/window_names.onnx", b"names")
    put("models/window_id.onnx", b"second-reading")
    put("models/window_ribbon.onnx", b"ribbon")
    out = Path("Shiro")
    pack.build(out, **project)
    assert {p.name for p in (out / "models/people").iterdir()} == files.keys()
    assert (out / "shira/people.py").is_file()
    assert (out / "models/drag_seams.onnx").read_bytes() == b"seams"
    assert (out / "models/arc.npz").read_bytes() == b"arc"
    assert (out / "models/window_lens.onnx").read_bytes() == b"lens"
    assert (out / "models/window_ink.onnx").read_bytes() == b"ink"
    assert (out / "models/window_numbers.onnx").read_bytes() == b"numbers"
    assert (out / "models/window_table.onnx").read_bytes() == b"table"
    assert (out / "models/window_names.onnx").read_bytes() == b"names"
    assert (out / "models/window_id.onnx").read_bytes() == b"second-reading"
    assert (out / "models/window_ribbon.onnx").read_bytes() == b"ribbon"
    assert "models/people/NOTICE.txt" in (out / "NOTICE.txt").read_text("utf8")
    put(pack.PEOPLE_DIR / "camp.onnx", b"bad")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        pack.build(Path("bad"), **project)


def test_sound_head_checks_both_licence_and_weights(project, monkeypatch):
    weights = put("models/vocal-events.npz", b"head")
    license_path = put("models/licenses/VocalSound-CC-BY-SA-4.0.txt", b"terms")
    monkeypatch.setattr(pack, "VOCAL_EVENTS", pack.digest(weights))
    monkeypatch.setattr(pack, "VOCAL_TERMS", pack.digest(license_path))
    out = Path("sound")
    pack.build(out, **project)
    assert (out / weights).read_bytes() == b"head"
    assert (out / "licenses" / license_path.name).read_bytes() == b"terms"
    assert "VocalSound" in (out / "NOTICE.txt").read_text("utf8")
    license_path.write_bytes(b"modified")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        pack.build(Path("changed"), **project)
    weights.write_bytes(b"bad")
    with pytest.raises(ValueError, match="vocal-events"):
        pack.build(Path("bad"), **project)


def test_arc_only_ships_complete_integer_grids(project):
    sample = [{"input": [[0, 7], [9, 1]], "output": [[3]]}]
    good = {"train": sample, "test": sample}
    known = put("data/arc/1234abcd.json", pack.as_json(good))
    put("data/arc/personal.json", b"private")
    put("data/arc/abcde123.txt", b"private")
    put("data/arc/subdir/abcde123.json", b"private")
    out = Path("Shiro")
    pack.build(out, **project)
    assert list((out / "data/arc").iterdir()) == [out / known]
    assert (out / known).read_bytes() == known.read_bytes()
    put(known, pack.as_json({**good, "profile": "private"}))
    with pytest.raises(ValueError, match="ARC grid"):
        pack.build(Path("bad"), **project)
    for broken in ([], [1], [[True]], [[10]], [[0], [0, 1]], [[1] * 31]):
        assert not pack.valid_arc(
            {**good, "test": [{"input": broken, "output": [[0]]}]}
        )


def practice_bmp(bits=24):
    n = 288 * 288 * 3
    return struct.pack(
        "<2sI4xIIiiHHII16x", b"BM", n + 54, 54, 40, 288, 288, 1, bits, 0, n
    ) + bytes(n)


def test_practice_game_with_credits_and_project_license(project):
    folder = Path("demos")
    put(folder / "photo01.bmp", practice_bmp())
    put(folder / "photo42.bmp", practice_bmp())
    put(folder / "CREDITS.txt", "Автор фото".encode())
    put(folder / "raw.bmp", b"private")
    put(folder / "photo00.bmp", b"private")
    put(folder / "example.log", b"private")
    put(folder / "extra" / "photo02.bmp", b"private")
    put("LICENSE", b"Shiro test license")
    out = Path("game")
    pack.main(
        [
            "--output",
            str(out),
            "--wheels",
            "wheels",
            "--exe",
            "gui.exe",
            "--blocks",
            "gui.exe",
            "--blocks-assets",
            str(folder),
        ]
    )
    assert pack.verify(out)
    assert (out / "ShiroBlocks.exe").read_bytes() == Path("gui.exe").read_bytes()
    assert {p.name for p in (out / "practice").iterdir()} == {
        "photo01.bmp",
        "photo42.bmp",
        "CREDITS.txt",
    }
    assert (out / "LICENSE").read_bytes() == b"Shiro test license"
    assert "practice/CREDITS.txt" in (out / "NOTICE.txt").read_text("utf8")
    put(folder / "CREDITS.txt", b"new source")
    with pytest.raises(ValueError, match="source lock"):
        pack.build(
            Path("next"),
            blocks=Path("gui.exe"),
            blocks_assets=folder,
            locked=out / pack.INPUTS,
            **project,
        )


def test_practice_fail_closed_and_no_implied_project_license(project):
    out = Path("game")
    pack.build(out, **project)
    assert not (out / "ShiroBlocks.exe").exists() and not (out / "practice").exists()
    assert "No license for the original Shiro" in (out / "NOTICE.txt").read_text("utf8")
    folder = Path("practice")
    put(folder / "photo01.bmp", practice_bmp())
    with pytest.raises(ValueError, match="CREDITS"):
        pack.build(Path("bad"), blocks_assets=folder, **project)
    put(folder / "CREDITS.txt", b"credits")
    for data in (practice_bmp(32), practice_bmp() + b"extra", b"truncated"):
        put(folder / "photo01.bmp", data)
        with pytest.raises(ValueError, match="BMP"):
            pack.build(Path("bad"), blocks_assets=folder, **project)
    with pytest.raises(ValueError, match="PE32"):
        pack.build(Path("bad"), blocks=folder / "CREDITS.txt", **project)


def test_needle_and_runtime_plugins_are_limited_to_reviewed_inputs(project):
    for module in ("boards", "initiative", "needle"):
        put(f"shira/{module}.py", b"import math\n")
    put("models/needle.onnx", b"detector")
    put("models/needle_fast-2.onnx", b"fast")
    for name in (
        "models/needle.onnx.data",
        "models/needle.user.onnx",
        "models/needle.json",
        "models/needle/private.onnx",
        "models/needle-train.pt",
        "shira/train_needle.py",
        "runs/needle/private.wav",
    ):
        put(name, b"private")
    exe = put("runs/needle/src.exe", Path("gui.exe").read_bytes())
    out = Path("demo")
    pack.main(
        [
            "--output",
            str(out),
            "--wheels",
            "wheels",
            "--exe",
            "gui.exe",
            "--needle",
            str(exe),
            "--lite",
        ]
    )
    assert pack.verify(out)
    assert (out / "ShiroNeedle.exe").read_bytes() == exe.read_bytes()
    assert not (out / "ShiroBlocks.exe").exists()
    manifest = json.loads((out / pack.INPUTS).read_text())
    assert manifest["needle"] is True
    assert manifest["inputs_sha256"]["ShiroNeedle.exe"] == pack.digest(exe)
    assert "ShiroNeedle.exe" in (out / "NOTICE.txt").read_text("utf8")
    for module in ("boards", "initiative", "needle"):
        assert (out / f"shira/{module}.py").is_file()
    assert {p.name for p in (out / "models").glob("needle*")} == {
        "needle.onnx",
        "needle_fast-2.onnx",
    }
    assert all((out / n).read_bytes() != b"private" for n in pack.inventory(out))
    with pytest.raises(ValueError, match="source lock"):
        pack.build(Path("bad"), lite=True, locked=out / pack.INPUTS, **project)
    with pytest.raises(ValueError, match="PE32"):
        pack.build(Path("bad"), needle=Path("models/needle.onnx"), **project)
    with pytest.raises(SystemExit):
        pack.main(["--verify", str(out), "--needle", str(exe)])
    with pytest.raises(SystemExit):
        pack.main(["--add-nano", str(out), "--nano", "nano", "--needle", str(exe)])
    Path("models/needle_copy.onnx").symlink_to("needle.onnx")
    with pytest.raises(ValueError):
        pack.build(Path("bad"), **project)


@pytest.mark.parametrize(
    "key,pin,version",
    [
        ("chase", "CHASE_SHA", "1.1"),
        ("prism", "PRISM_SHA", "1.0"),
        ("prism", "PRISM_COAST_SHA", "1.1"),
        ("prism", "PRISM_LESSON_SHA", "1.2"),
    ],
)
def test_practice_optional_locked_archive(project, monkeypatch, key, pin, version):
    stem = "Shiro" + key.title()
    flag = "--" + key
    ordinary = Path("ordinary")
    pack.build(ordinary, lite=True, **project)
    assert not (ordinary / "practice" / stem).exists()
    assert not json.loads((ordinary / pack.INPUTS).read_text())[key]
    assert stem not in (ordinary / "NOTICE.txt").read_text("utf8")

    sources = {
        f"{stem}/{stem}.exe": Path("gui.exe").read_bytes(),
        f"{stem}/START.txt": b"checked instructions",
        f"{stem}/CHECKSUMS.txt": b"inner checksums",
        f"{stem}/notices/LLVM-LICENSE.txt": b"license",
        "other.exe": b"private",
    }
    arc = bundle("runs/sample.zip", sources)
    put("runs/private.txt", b"private")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        pack.build(Path("bad"), **{key: arc}, **project)
    monkeypatch.setattr(pack, pin, pack.digest(arc))
    out = Path("demo")
    pack.main(
        [
            "--output",
            str(out),
            "--wheels",
            "wheels",
            "--exe",
            "gui.exe",
            flag,
            str(arc),
            "--lite",
        ]
    )
    assert pack.verify(out)
    for name, data in sources.items():
        if name.startswith(f"{stem}/"):
            assert (out / "practice" / name).read_bytes() == data
    assert all((out / n).read_bytes() != b"private" for n in pack.inventory(out))
    assert f"{stem}.exe {version}" in (out / "NOTICE.txt").read_text("utf8")
    if key == "prism":
        assert "PrismarineJS" in (out / "NOTICE.txt").read_text("utf8")
    meta = json.loads((out / pack.INPUTS).read_text())
    assert meta[key] and not meta["needle"] and not meta["blocks"]
    assert meta["inputs_sha256"][stem + ".zip"] == pack.digest(arc)
    with pytest.raises(SystemExit):
        pack.main(["--verify", str(out), flag, str(arc)])
    with pytest.raises(SystemExit):
        pack.main(["--add-nano", str(out), "--nano", "nano", flag, str(arc)])
    bad = bundle("runs/bad.zip", {f"{stem}/{stem}.exe": b"bad"})
    monkeypatch.setattr(pack, pin, pack.digest(bad))
    with pytest.raises(ValueError, match="PE32"):
        pack.build(Path("bad"), **{key: bad}, **project)


def test_arc_runtime_and_verified_notice_only(project, monkeypatch):
    pair = [{"input": [[0, 1]], "output": [[1, 0]]}]
    put("data/arc/1234abcd.json", pack.as_json({"train": pair, "test": pair}))
    notice = put("data/arc/NOTICE.txt", b"sample ARC attribution")
    put("data/arc/LICENSE.txt", b"do not duplicate")
    put("shira/arc.py", b"import numpy\n")
    put("shira/arc_task.py", b"from .arc import solve\n")
    monkeypatch.setattr(pack, "ARC_NOTICE", pack.digest(notice))
    root = Path("Shiro")
    pack.build(root, **project)
    assert (root / "shira/arc.py").is_file()
    assert (root / "shira/arc_task.py").is_file()
    assert (root / notice).read_bytes() == notice.read_bytes()
    assert not (root / "data/arc/LICENSE.txt").exists()
    put(notice, b"modified")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        pack.build(Path("bad"), **project)


def _speech_fixture(monkeypatch):
    folder = Path("runs/exported")
    files = {}
    for key in ("text.onnx", "prior.onnx", "flow.onnx", "vocos.onnx"):
        files[key] = pack.digest(put(folder / key, key.encode()))
    put(folder / "speaker.wav", b"private")
    put(folder / "personal.npz", b"private")
    put(folder / "training.json", b"private")
    gaps = put("models/voice_boundaries.npz", b"gaps")
    monkeypatch.setattr(pack, "VOICE_BOUNDARIES", pack.digest(gaps))
    profile = put("models/voice_profile.npz", b"timing")
    expression = put("models/voice_expression.npz", b"intonation")
    monkeypatch.setattr(pack, "VOICE_EXPRESSION", pack.digest(expression))
    voice = put("models/voice_gestures.npz", b"gestures")
    monkeypatch.setattr(pack, "VOICE_GESTURES", pack.digest(voice))
    tint = put("models/voice_tint.npz", b"tint")
    monkeypatch.setattr(pack, "VOICE_TINT", pack.digest(tint))
    gesture = put("models/voice_reactions.npz", b"reaction")
    monkeypatch.setattr(pack, "VOICE_REACTIONS", pack.digest(gesture))
    clusters = put("models/voice_clusters.npz", b"joints")
    monkeypatch.setattr(pack, "VOICE_CLUSTERS", pack.digest(clusters))
    release = put("models/voice_release.npz", b"release")
    monkeypatch.setattr(pack, "VOICE_RELEASE", pack.digest(release))
    stress = put("models/voice_stress.bin", b"stress")
    monkeypatch.setattr(pack, "VOICE_STRESS", pack.digest(stress))
    diction = put("models/voice_diction.npz", b"diction")
    monkeypatch.setattr(pack, "VOICE_DICTION", pack.digest(diction))
    dialogue = put("models/voice_dialogue.npz", b"link")
    monkeypatch.setattr(pack, "VOICE_DIALOGUE", pack.digest(dialogue))
    notice = put("models/licenses/Vocos-MIT.txt", b"published license")
    monkeypatch.setattr(pack, "MEL", files)
    monkeypatch.setattr(pack, "VOICE_PROFILE", pack.digest(profile))
    monkeypatch.setattr(pack, "VOCOS_MIT", pack.digest(notice))
    return folder


def test_streaming_speech_graphs_and_profile_are_pinned(project, monkeypatch):
    folder = _speech_fixture(monkeypatch)
    pack.build(Path("out"), mel=folder, **project)
    assert sorted(x.name for x in Path("out/base/mel").iterdir()) == sorted(pack.MEL)
    assert Path("out/base/voice_gestures.npz").read_bytes() == b"gestures"
    assert Path("out/base/voice_profile.npz").read_bytes() == b"timing"
    assert Path("out/base/voice_tint.npz").read_bytes() == b"tint"
    assert Path("out/base/voice_reactions.npz").read_bytes() == b"reaction"
    assert Path("out/base/voice_expression.npz").read_bytes() == b"intonation"
    assert Path("out/base/voice_release.npz").read_bytes() == b"release"
    assert Path("out/base/voice_clusters.npz").read_bytes() == b"joints"
    assert Path("out/base/voice_stress.bin").read_bytes() == b"stress"
    assert Path("out/base/voice_boundaries.npz").read_bytes() == b"gaps"
    assert Path("out/base/voice_diction.npz").read_bytes() == b"diction"
    assert Path("out/base/voice_dialogue.npz").read_bytes() == b"link"
    manifest = json.loads(Path("out", pack.INPUTS).read_text())
    assert manifest["mel"] and not manifest["office"]
    assert not any(
        p.name in ("personal.npz", "training.json", "speaker.wav")
        for p in Path("out").rglob("*")
    )
    assert pack.verify(Path("out"))
    put("models/voice_gestures.npz", b"other")
    with pytest.raises(ValueError, match="SHA-256"):
        pack.build(Path("changed"), mel=folder, **project)
    assert not Path("changed").exists()
    put("models/voice_gestures.npz", b"gestures")
    put("models/voice_expression.npz", b"other")
    with pytest.raises(ValueError, match="SHA-256"):
        pack.build(Path("changed"), mel=folder, **project)
    assert not Path("changed").exists()
    put("models/voice_expression.npz", b"intonation")
    put("models/voice_tint.npz", b"other")
    with pytest.raises(ValueError, match="SHA-256"):
        pack.build(Path("changed"), mel=folder, **project)
    assert not Path("changed").exists()
    put("models/voice_tint.npz", b"tint")
    put("models/voice_reactions.npz", b"other")
    with pytest.raises(ValueError, match="SHA-256"):
        pack.build(Path("changed"), mel=folder, **project)
    assert not Path("changed").exists()
    put("models/voice_reactions.npz", b"reaction")
    put("models/voice_dialogue.npz", b"incompatible")
    with pytest.raises(ValueError, match="SHA-256"):
        pack.build(Path("changed"), mel=folder, **project)
    assert not Path("changed").exists()
    put("models/voice_dialogue.npz", b"link")
    put("models/voice_profile.npz", b"incompatible")
    with pytest.raises(ValueError, match="SHA-256"):
        pack.build(Path("changed"), mel=folder, **project)
    assert not Path("changed").exists()


def test_only_the_shared_vocoder_may_be_linked(project, monkeypatch):
    folder = _speech_fixture(monkeypatch)
    src = folder / "vocos.onnx"
    dest = Path("shared.onnx").absolute()
    src.rename(dest)
    try:
        src.symlink_to(dest)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks unavailable")
    pack.build(Path("out"), mel=folder, **project)
    assert not Path("out/base/mel/vocos.onnx").is_symlink()
    assert Path("out/base/mel/vocos.onnx").read_bytes() == b"vocos.onnx"
    model = folder / "text.onnx"
    model.rename("other.onnx")
    model.symlink_to(Path("other.onnx").absolute())
    with pytest.raises(ValueError, match="regular file"):
        pack.build(Path("bad"), mel=folder, **project)
    assert not Path("bad").exists()


def test_first_run_guide_and_reviewed_practice_files(tmp_path):
    root = tmp_path / "package"
    pack.practice_guide(pack.Package(root), True)
    text = (root / "START.txt").read_text("utf-8-sig")
    assert "Shiro.exe" in text and "F9" in text
    sample = root / "Расписание.txt"
    assert sample.read_text("utf-8") == Path("data/agenda/example.txt").read_text("utf-8")
    assert b"13:15" in sample.read_bytes()
    folder = root / "PracticeOffice"
    assert (folder / "00 Начни здесь.txt").is_file()
    assert sum(f.is_file() for f in folder.rglob("*")) == 20
    assert not any(
        f.suffix.lower() in {".exe", ".cmd", ".bat"} for f in folder.rglob("*")
    )


def test_only_verified_compact_asr_is_packaged(project, monkeypatch):
    alternative = put("other/converted.bin", b"reduced-range weights").resolve()
    out = Path("Shiro")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        pack.build(out, compact_asr=alternative, **project)
    assert not out.exists()
    before = pack.digest(Path(".local/models/tone.onnx"))
    monkeypatch.setattr(pack, "COMPACT_ASR", pack.digest(alternative))
    sha = pack.build(out, compact_asr=alternative, **project)
    assert pack.verify(out, sha) == sha
    info = json.loads((out / "SOURCES.json").read_text("utf8"))
    assert info["compact_asr"]
    assert info["inputs_sha256"]["converted/tone-cpu-q7.onnx"] == pack.COMPACT_ASR
    assert ".local/models/tone.onnx" not in info["inputs_sha256"]
    assert str(alternative) not in str(info)
    assert pack.digest(out / "base/tone.onnx") == pack.COMPACT_ASR
    assert pack.digest(Path(".local/models/tone.onnx")) == before
    assert [p.name for p in out.rglob("*tone*")] == ["tone.onnx"]

def test_qr_wheel_preserves_binary_loader_and_license(tmp_path):
    name = "zxing_cpp-3.2.3-cp312-abi3-win_amd64.whl"
    wheel = pack.WHEELS / name
    if not wheel.is_file():
        pytest.skip("requires the pinned Windows zxing-cpp wheel")
    pkg = pack.Package(tmp_path)
    pkg.archive(wheel, name, pack.RUNTIME[name], "runtime/", pack.wheel_file)
    base = tmp_path / "runtime"
    assert (base / "zxingcpp/__init__.py").is_file()
    assert (base / "zxingcpp/zxingcpp.pyd").read_bytes()[:2] == b"MZ"
    assert len(list((base / "zxing_cpp.libs").glob("msvcp140-*.dll"))) == 1
    license_file = base / "zxing_cpp-3.2.3.dist-info/licenses/LICENSE"
    assert "Apache License" in license_file.read_text("utf8")
    assert not (base / "zxingcpp/zxingcpp.pyi").exists()

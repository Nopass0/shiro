"""Prepare the Shiro x64 portable tree from reviewed local artifacts, offline.

Run from the repository root with Python 3.12. See docs/windows-package.md.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import io
import json
import os
import re
import runpy
import shutil
import stat
import struct
import subprocess
import sys
import tarfile
import tempfile
import tomllib
import wave
import zipfile
from pathlib import Path, PurePosixPath

TARGET = "x86_64-pc-windows-gnullvm"
EXE = Path("target", TARGET, "release", "shiro.exe")
WHEELS = Path("/workspace/scratch/wheels")
MSVCP = ("msvcp140.dll", "msvcp140_1.dll")
GGUF = "Qwen3.5-2B-Q4_K_M.gguf"
ENGINE = "llama-b13702-bin-win-vulkan-x64.zip"
GGUF_SHA = "aaf42c8b7c3cab2bf3d69c355048d4a0ee9973d48f16c731c0520ee914699223"
ENGINE_SHA = "72be151f754b5e830e946413c37798925c815341a566a3f306ecc0cec10325ba"
MIT_SHA = "94f29bbed6a22c35b992c5c6ebf0e7c92f13b836b90f36f461c9cf2f0f1d010d"
RUNTIME = {
    "python.zip": "4acbed6dd1c744b0376e3b1cf57ce906f9dc9e95e68824584c8099a63025a3c3",
    "numpy-2.2.6-cp312-cp312-win_amd64.whl": "c1f9540be57940698ed329904db803cf7a402f3fc200bfe599334c9bd84a40b2",
    "onnxruntime-1.24.4-cp312-cp312-win_amd64.whl": "535b29475ca42b593c45fbb2152fbf1cdf3f287315bf650e6a724a0a1d065cdb",
    "opencv_python_headless-4.12.0.88-cp37-abi3-win_amd64.whl": "86b413bdd6c6bf497832e346cd5371995de148e579b9774f8eba686dee3f5528",
    "tokenizers-0.22.2-cp39-abi3-win_amd64.whl": "c9ea31edff2968b44a88f97d784c2f16dc0729b8b143ed004699ebca91f05c48",
    "zxing_cpp-3.2.3-cp312-abi3-win_amd64.whl": "7b80a825bd22358c9d087626cbe31c107163a23be4324192525704983cd7bab9",
    "sentencepiece-0.2.1-cp312-cp312-win_amd64.whl": "4cdc7c36234fda305e85c32949c5211faaf8dd886096c7cea289ddc12a2d02de",
}
# Deliberately omit the earlier say.onnx and wave.onnx from .local/models.
COMPACT_ASR = "b7e843dee0e656374e778171f9eaf0fbf2cc40c3226da45b903f81d5f17d4c59"
BASE = {
    "accent.bin": "3612fcf980eb19ee96ce0be4ba633357acb0bed19b200a98bbb54ec205de1f0f",
    "asr_vocab.json": "9b5c1255eb3d2e2bcd3021fd9edb606fef735c3a3fc9841e56f3014829ea25a6",
    "det.onnx": "ee40e80071ba3a320d4efda75f3e22047a7d049e9bf7bcaaf9daea23fc21b935",
    "dict.txt": "3e95f1581557162870cacdba5af91a4c6be2890710d395b0c3c7578e7ee5e6eb",
    "events.csv": "cdf24d193e196d9e95912a2667051ae203e92a2ba09449218ccb40ef787c6df2",
    "rec.onnx": "dc6bf0e855247decce214ba6dae5bc135fa0ad725a5918a7fcfb59fad6c9cdee",
    "ru_scale.npy": "2591396eca223b0d6a0a6123d5d7ea2ca0fc61246ca51ddb48d2d76f9a1e942e",
    "ru_table.npy": "7b62599f6e655ae07dfc43395aa46dd35c92e255ff21d9db1f2c451dda08d52b",
    "ru_tokens.json": "139995a730139fb2158226e69c5879159c020a71c33c87d65124914663f618ad",
    "semantic.onnx": "f3b3f2d6ec6192c65ca88371d7cf67817153891575809cbb22cacf53d9733a7c",
    "tone.onnx": "707e4a282d5036304a0b8603ad83945840c3075f53c49911ef88c19bcc5a7d52",
    "vad.onnx": "a4a068cd6cf1ea8355b84327595838ca748ec29a25bc91fc82e6c299ccdc5808",
    "yamnet.onnx": "1510041dce24a2e9e84ec546807ac408ae496da6d1ed41bc3ccba649623f8e19",
}
MEL = {
    "text.onnx": "292359a2ff97cfb4c30d30d97bfd5755167b146b7c83fd8f939377dff78fa228",
    "prior.onnx": "a19d78ece0e8f5e7f7455cd91ceb025b8ccc15245d7d8b9f4842ceef76987679",
    "flow.onnx": "1d13e5883964a3a68cea7303fa77899d6ea9de1eb67628945a961ec3c1736674",
    "vocos.onnx": "66d25a15c1f3d659f7dcd7b9ddaeec034adcc58aadd37c34f9805517bbdb5d84",
}
VOICE_BOUNDARIES = "56cc46d2c337e49b738c60ae4717b6084cd2844feb4c179fdf942e4ad46255ef"
VOICE_GESTURES = "73d408e4d28f94ab004df8fb566d45bf23f72f3dba773c7a8febdc17eeed4ae6"
VOICE_EXPRESSION = "d9dc950bb59aff49796a7383803c795a5000beb7e71081eb33afeeb57745c822"
VOICE_TINT = "eb136d05e45dcf58dbc6273e5fdf8fdf0cc23f356cd0ed1fe39e8c3c2c432189"
VOICE_REACTIONS = "4f532db2e7edb9306c3924a7fd05442922eab3ae5829d807129422574192153b"
VOICE_CLUSTERS = "fc4dada87dd5af5634e5a582aca7734a95f40e53dfac65cab78cddeed7522b55"
VOICE_RELEASE = "9fe82386c72818a750157a6660893b0289243303e8ce6cad9189375551297f21"
VOICE_STRESS = "4b665e30b5e8336cb10447acb5af66627987933f3efd394c052f73e771fb92e1"
VOICE_DICTION = "3378f4941e153beae5777f17b17b0b1ecfe8a449ab044f83fd72de84ae11df45"
VOICE_DIALOGUE = "40958c291a58fd3350094b070665f862fa9f77c8645f84ba9c316ba40eea7b9b"
VOICE_PROFILE = "99ddccdc2873320a8400687f03bfaeccd8d0efe27e4f8ab5983bb366a1578ea3"
VOCOS_MIT = "23adeb0496b0d2143f59ce26a7fe414b9eae11907cfe7102a3959479c2c33d5c"
TIMBRE = {
    "say.onnx": "0abe006cad4b0d5fa15a81902a942bc8595071111f97119c8cb7635f84e86708",
    "wave.onnx": "94800fe8b957268b7b6d8773647b0a9e6f98a4e2a9abf1801f86a20c6eb94cc0",
}
MODELS = [
    "affect.npz",
    "smalltalk.npz",
    "situations.onnx",
    "commands.onnx",
    "detector.onnx",
    "draft.npz",
    "events.npz",
    "icons.onnx",
    "planner.npz",
    "policy.npz",
    "roles.onnx",
    "router.npz",
    "request_short.npz",
    "request_long.npz",
    "slot_ear.npz",
    "one_value.npz",
    "point_speech.npz",
    "known_audio.npz",
    "slot_words.tsv",
    "stepper.npz",
]
VOCAL_EVENTS = "fbad24e2e1af46b8d4f4e7221326221d612627ed4bc5de126d444fd33585f9a5"
VOCAL_TERMS = "7abe19ec9bb73b36141b999b861d24ad855e808bafe0f81e84cce28556f6c297"
OPTIONAL_MODELS = (
    "anticipate.npz",
    "preview.npz",
    "race_ear.npz",
    "race_query.npz",
    "answer_match.npz",
    "answer_select.npz",
    "windows_help.npz",
    "help_acoustic.npz",
    "help_context.npz",
    "reader_fields.npz",
    "reader_records.onnx",
    "reader_prose.onnx",
    "reader_quality.npz",
    "reader_names.npz",
    "reader_memos.onnx",
    "recollect.onnx",
    "recollect_edit.onnx",
    "reader_review.onnx",
    "reader_memo_quality.npz",
    "drag.onnx",
    "drag_seams.onnx",
    "arc.npz",
    "arc_route.npz",
    "phrasing.npz",
    "phrase_context.npz",
    "phrase_gate.npz",
    "agenda_clock.npz",
    "draft_intent.npz",
    "agenda_purpose.npz",
    "panel.onnx",
    "desk.npz",
    "work_meaning.npz",
    "work_transfer.onnx",
    "sight.npz",
    "brief.npz",
    "dots.npz",
    "glyphs.onnx",
    "glyph_check.onnx",
    "window_control.npz",
    "window_panel.npz",
    "window_select.npz",
    "window_box.npz",
    "window_caption.onnx",
    "window_lens.onnx",
    "window_swift.onnx",
    "window_ink.onnx",
    "window_numbers.onnx",
    "window_table.onnx",
    "window_names.onnx",
    "window_id.onnx",
    "window_ribbon.onnx",
    "window_point.npz",
    "window_symbol.npz",
    "window_read.onnx",
    "office_focus.npz",
    "print.onnx",
    "display.onnx",
    "read_target.npz",
)
ARC_NOTICE = "846800b0191908e989d92ec7f83faa7829e149a64448fc19f24dd6042e6a1a23"
PEOPLE_DIR = Path("runs/people/models/people")
PEOPLE_FILES = {
    "yunet.onnx": "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
    "sface.onnx": "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79",
    "camp.onnx": "dd1740aa1e1ffa3895f96aef2166b8af2bb2ad09c00769dd275ee36aef6a2a7f",
    "YuNet-MIT.txt": "c83b8120c50ccbd4c4f96edf53141bdd566ebb8f8e9227e415326aa1b1aba958",
    "Apache-2.0.txt": "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30",
    "NOTICE.txt": "009f4c89a9561e21000c1a9e2f0a8c08cd846c21193a41aad44077e621ababc4",
}
# Named, short, prepared assets only. Never glob an audio folder for shipping.
GESTURE_NAMES = """
ack agree aha aha_full ahem ambiguous break breathe burst call cheer chuckle clicks
cliff confirm continue count delight done effort explain found found_fun found_hush
found_neutral gasp giggle go greeting groan grunt guess hello here hmm idea interrupt
invite joking laugh link listen login meet missing move mumble name oops plan ponder
pop pops present puff quiet ready relief retry right scream secret see serious show shy
sigh sniff start steady stop stress support surprise swipe swoop think tired trick
trill tsk tut verify warble warm welcome whisper whistle whistle_low win wonder works yawn
"""
GESTURES = tuple(GESTURE_NAMES.split())
NANO_MODULES = ("codec", "fast_nano", "nano_cache")
NANO_CORE = {
    "global.onnx",
    "local.onnx",
    "codec16.onnx",
    "tokenizer.model",
    "tables.npz",
}
NANO_PINS = {
    "tokenizer.model": "c353ee1479b536bf414c1b247f5542b6607fb8ae91320e5af1781fee200fddff",
    "codec16.onnx": "bc464feb6b32ba581b1a6cfb81b9713ec5b594c86607ed72bd2a74e7c8500354",
}
NANO_TABLES = {
    "text.npy",
    "audio.npy",
    "styles.npy",
    "prefix.npy",
    "after.npy",
    "suffix.npy",
    "ref.npy",
}
PRISM_SHA = "49199528cb88eabccc585cc89504884bc0b4fbbecec30c1d85f3f3adb5ca961f"
PRISM_COAST_SHA = "95fe1d8b1c5d702d751911ff9d9c294e8a01786f9ee92f72bb93039d6d56b27e"
PRISM_LESSON_SHA = "f391a037d3ae52d5217074d57e2d88ef735a65e18ac7e1466a3d03821ac53f66"
CHASE_SHA = "196ff09b9af645393ce31c7cfe784e453e5c9651cde802ebe69b341bc6424794"
NANO_SUMS = "NANO-SHA256SUMS"
NANO_INPUTS = "NANO-SOURCES.json"
SPM = "sentencepiece-0.2.1-cp312-cp312-win_amd64.whl"
PTH = b"python312.zip\n.\n..\nimport site\n"
SUMS = "SHA256SUMS"
INPUTS = "SOURCES.json"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def as_json(data):
    return (
        json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    ).encode()


def safe_name(name):
    """Reject names that alias another path under Win32 or escape the tree."""
    for part in name.split("/"):
        if (
            not part
            or part.endswith((" ", "."))
            or re.search(r'[<>:"\\|?*\x00-\x1f]', part)
            or re.fullmatch(r"(?i:con|prn|aux|nul|com[1-9]|lpt[1-9])(?:\..*)?", part)
        ):
            raise ValueError(f"invalid Windows path {name!r}")
    return name


def regular(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"expected regular file: {path}")


class Package:
    def __init__(self, root, test_links=False):
        self.root = root
        self.test_links = test_links
        self.sources = {}
        self.paths = set()

    def source(self, path, key=None, expected=None):
        regular(path)
        key = safe_name(key or path.as_posix())
        actual = digest(path)
        if expected and expected != actual:
            raise ValueError(f"SHA-256 mismatch: {key} ({actual})")
        if self.sources.setdefault(key, actual) != actual:
            raise ValueError(f"input changed while packaging: {key}")
        return actual

    def destination(self, name):
        key = safe_name(name).casefold()
        if key in self.paths:
            raise ValueError(f"duplicate path: {name}")
        self.paths.add(key)
        dest = self.root / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        return dest

    def write(self, name, data):
        with self.destination(name).open("xb") as f:
            f.write(data)

    def copy(self, path, name=None, *, expected=None, key=None, weight=False):
        actual = self.source(path, key, expected)
        dest = self.destination(name or path.as_posix())
        if self.test_links and weight and path.stat().st_size >= 1 << 20:
            # Never chmod, touch or rewrite a linked file.
            os.link(path, dest)
        else:
            shutil.copyfile(path, dest)
            if digest(dest) != actual:
                raise ValueError(f"file changed while copying: {dest.name}")

    def archive(self, path, key, expected, prefix, select):
        self.source(path, key, expected)
        with zipfile.ZipFile(path) as archive:
            for info in archive.infolist():
                name = safe_name(info.filename.removesuffix("/"))
                if stat.S_ISLNK(info.external_attr >> 16):
                    raise ValueError(f"symlink in archive: {name}")
                if info.is_dir() or not select(name):
                    continue
                dest = self.destination(prefix + name)
                with archive.open(info) as src, dest.open("xb") as out:
                    shutil.copyfileobj(src, out, 1 << 20)


def wheel_file(name):
    p = PurePosixPath(name)
    # Keep all license notices even under development header directories.
    if re.search("^(LICENSE|LICENCE|NOTICE|ThirdPartyNotices)", p.name, re.IGNORECASE):
        return True
    if p.parts[0].endswith(".dist-info"):
        return p.name in ("METADATA", "WHEEL")
    if set(p.parts) & {
        "tests",
        "test",
        "_examples",
        "examples",
        "benchmarks",
        "testing",
        "_pyinstaller",
        "doc",
        "f2py",
        "datasets",
        "include",
        "__pycache__",
    }:
        return False
    if p.name in ("conftest.py", "testutils.py") or "_tests." in p.name:
        return False
    if p.parts[0] == "onnxruntime" and len(p.parts) >= 3 and p.parts[1] != "capi":
        return False
    if p.name.startswith("opencv_videoio_ffmpeg") or name.startswith(
        "tokenizers/tools/"
    ):
        return False
    return p.suffix in {".py", ".pyd", ".dll", ".bin"}


def runtime(pkg, wheels):
    for item, sha in RUNTIME.items():
        if item == SPM:
            continue
        select = (
            (lambda n: n != "python312._pth") if item == "python.zip" else wheel_file
        )
        pkg.archive(wheels / item, "wheels/" + item, sha, "runtime/", select)
    pkg.write("runtime/python312._pth", PTH)


def engine(pkg, lite):
    gguf = Path(".local/gguf")
    pattern = re.compile(
        r"(ggml(-cpu-[a-z0-9]+|-base|-vulkan)?|llama|libomp)\.dll|LICENSE-LLVM-OpenMP"
    )
    pkg.archive(
        gguf / ENGINE,
        "gguf/" + ENGINE,
        ENGINE_SHA,
        "gguf/llama/",
        lambda name: name != "ggml-cpu-sapphirerapids.dll" and pattern.fullmatch(name),
    )
    pkg.copy(gguf / "llama/LICENSE", "gguf/llama/LICENSE", expected=MIT_SHA)
    if not lite:
        pkg.copy(gguf / GGUF, "gguf/" + GGUF, expected=GGUF_SHA, weight=True)


def runtime_python(module, data):
    """Keep inference code and exclude optional training backends."""
    if module == "mel":
        # The public Synth accepts a local reference checkpoint in development.
        # Keep its signature, reject that argument in the portable edition and
        # retain only the ONNX branch in the three inference stages.
        class PortableMel(ast.NodeTransformer):
            def visit_If(self, node):
                test = ast.unparse(node.test)
                if node.orelse and test == "model is not None":
                    node.body = ast.parse(
                        'raise ValueError("portable speech requires ONNX")'
                    ).body
                elif node.orelse and test == "self.net is not None":
                    return node.orelse
                return self.generic_visit(node)

        tree = ast.parse(data)
        for cls in tree.body:
            if isinstance(cls, ast.ClassDef) and cls.name == "Synth":
                if ast.get_docstring(cls):
                    cls.body[0].value = ast.Constant("Offline speech using ONNX.")
                for fn in cls.body:
                    if isinstance(fn, ast.FunctionDef) and fn.name in {
                        "__init__",
                        "sentence",
                    }:
                        PortableMel().visit(fn)
        return (ast.unparse(tree) + "\n").encode("utf-8")
    if module not in {"draft_data", "corpus"}:
        return data
    source = data.decode("utf8")
    wanted = (
        {"dialogue"}
        if module == "corpus"
        else {"END", "PAD", "TOP", "K", "H", "SYSTEM_RU", "chat_prompt"}
    )
    parts = ["from pathlib import Path"] if module == "corpus" else []
    for node in ast.parse(source).body:
        if isinstance(node, ast.FunctionDef):
            name = node.name
        elif isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
        else:
            continue
        if name in wanted:
            parts.append(ast.get_source_segment(source, node))
            wanted.remove(name)
    if wanted:
        raise ValueError(f"missing runtime definitions in {module}: {sorted(wanted)}")
    return ("\n\n".join(parts) + "\n").encode()


def modules(pkg, nano):
    # FastNano imports SentencePiece only when optional weights are active.
    allowed = sys.stdlib_module_names | {
        "cv2",
        "onnxruntime",
        "tokenizers",
        "numpy",
        "sentencepiece",
    }
    pending = {"worker", "audio_worker", "__init__"}
    # Explicit plug-ins may be loaded by name instead of a static import.
    for module in (
        "episodes",
        "colorvoice",
        "people",
        "boards",
        "initiative",
        "needle",
        "arc",
        "arc_task",
        "mel",
        "mel_stream",
        "mel_sampler",
        "shift",
        "window_control",
        "window_select",
        "window_address",
        "window_paper",
        "window_box",
        "window_units",
        "window_locale",
        "window_point",
        "window_swift",
        "office_recovery",
    ):
        if Path("shira", module + ".py").is_file():
            pending.add(module)
    if nano:
        pending.update(NANO_MODULES)
    seen = set()
    while pending:
        module = min(pending)
        pending.remove(module)
        if module in seen:
            continue
        seen.add(module)
        pieces = module.split(".")
        if (
            not all(
                re.fullmatch("[a-z_][a-z_0-9]*", key) and not key.startswith("train_")
                for key in pieces
            )
            or len(pieces) > 1
            and pieces[0] != "deskwork"
        ):
            raise ValueError(f"invalid runtime dependency: {module}")
        if module == "deskwork":
            path = Path("shira", "deskwork", "__init__.py")
        else:
            path = Path("shira", *pieces).with_suffix(".py")
        if path.parent.is_symlink():
            raise ValueError(f"unexpected source symlink: {module}")
        prefix = "shira.deskwork." if pieces[0] == "deskwork" else "shira."
        pkg.source(path)
        data = runtime_python(module, path.read_bytes())
        tree = ast.parse(data, filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                if node.level > 1:
                    raise ValueError(f"unsupported import in {module}")
                if not node.module:
                    names = [prefix + alias.name for alias in node.names]
                elif node.module == "shira":
                    names = ["shira." + alias.name for alias in node.names]
                else:
                    names = [(prefix if node.level else "") + node.module]
            else:
                continue
            for name in names:
                if name.startswith("shira."):
                    child = name.split(".", 1)[1]
                    if child.startswith("deskwork."):
                        pending.add("deskwork")
                    if child not in NANO_MODULES or nano or node in tree.body:
                        pending.add(child)
                elif name.partition(".")[0] not in allowed:
                    raise ValueError(f"unexpected import in {module}: {name}")
        pkg.write(path.as_posix(), data)


def gestures(pkg):
    folder = Path("assets/voice")
    table = folder / "lines.json"
    if not set(json.loads(table.read_text("utf8"))) <= set(GESTURES):
        raise ValueError("review new voice clips before adding them to the allowlist")
    pkg.copy(table)
    for name in GESTURES:
        path = folder / (name + ".wav")
        pkg.source(path)
        # Rewrite only the container header to remove any recording metadata.
        with wave.open(str(path), "rb") as src:
            count = src.getnframes()
            if (src.getsampwidth(), src.getnchannels(), src.getframerate()) != (
                2,
                1,
                24000,
            ) or not 0 < count <= 12 * 24000:
                raise ValueError(f"unexpected clip format: {name}")
            pcm = src.readframes(count)
            if len(pcm) != count * 2:
                raise ValueError(f"truncated clip: {name}")
        out = io.BytesIO()
        with wave.open(out, "wb") as dst:
            dst.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
            dst.writeframes(pcm)
        pkg.write(path.as_posix(), out.getvalue())


def nano_files(pkg, folder):
    if folder.is_symlink() or not folder.is_dir():
        raise ValueError("invalid Nano directory")
    for f in folder.iterdir():
        regular(f)
        if f.name not in NANO_CORE and not re.fullmatch(r"demo[^/]*\.wav", f.name):
            raise ValueError(f"unexpected Nano file: {f.name}")
    for name in sorted(NANO_CORE):
        f = folder / name
        regular(f)
        if not f.stat().st_size:
            raise ValueError(f"empty Nano file: {name}")
        if name == "tables.npz":
            with zipfile.ZipFile(f) as z:
                if (
                    len(z.namelist()) != len(NANO_TABLES)
                    or set(z.namelist()) != NANO_TABLES
                ):
                    raise ValueError("unexpected Nano table layout")
        key = "base/nano/" + name
        pkg.copy(f, key, key=key, expected=NANO_PINS.get(name), weight=True)


def live_voice(pkg, folder):
    """Ship exactly the pinned speech graphs. No raw references or training audio."""
    if folder.is_symlink() or not folder.is_dir():
        raise ValueError("expected a regular live speech export folder")
    for name, pin in MEL.items():
        src = folder / name
        # scripts.mel_export links the shared vocoder. Resolve that one file
        # once, check its content and put a regular file in the portable tree.
        if name == "vocos.onnx" and src.is_symlink():
            src = src.resolve(strict=True)
        key = "base/mel/" + name
        pkg.copy(src, key, key=key, expected=pin, weight=True)
    pkg.copy(
        Path("models/voice_boundaries.npz"),
        "base/voice_boundaries.npz",
        expected=VOICE_BOUNDARIES,
        weight=True,
    )
    pkg.copy(
        Path("models/voice_profile.npz"),
        "base/voice_profile.npz",
        expected=VOICE_PROFILE,
        weight=True,
    )
    pkg.copy(
        Path("models/voice_stress.bin"),
        "base/voice_stress.bin",
        expected=VOICE_STRESS,
        weight=True,
    )
    pkg.copy(
        Path("models/voice_clusters.npz"),
        "base/voice_clusters.npz",
        expected=VOICE_CLUSTERS,
        weight=True,
    )
    pkg.copy(
        Path("models/voice_release.npz"),
        "base/voice_release.npz",
        expected=VOICE_RELEASE,
        weight=True,
    )
    pkg.copy(
        Path("models/voice_diction.npz"),
        "base/voice_diction.npz",
        expected=VOICE_DICTION,
        weight=True,
    )
    pkg.copy(
        Path("models/voice_dialogue.npz"),
        "base/voice_dialogue.npz",
        expected=VOICE_DIALOGUE,
        weight=True,
    )
    pkg.copy(
        Path("models/voice_expression.npz"),
        "base/voice_expression.npz",
        expected=VOICE_EXPRESSION,
        weight=True,
    )
    pkg.copy(
        Path("models/voice_gestures.npz"),
        "base/voice_gestures.npz",
        expected=VOICE_GESTURES,
        weight=True,
    )
    pkg.copy(
        Path("models/voice_tint.npz"),
        "base/voice_tint.npz",
        expected=VOICE_TINT,
        weight=True,
    )
    pkg.copy(
        Path("models/voice_reactions.npz"),
        "base/voice_reactions.npz",
        expected=VOICE_REACTIONS,
        weight=True,
    )
    pkg.copy(
        Path("models/licenses/Vocos-MIT.txt"),
        "licenses/Vocos-MIT.txt",
        expected=VOCOS_MIT,
    )


def optional_files(pkg):
    """Allow published models and ARC grids, never a user's profiles or logs."""
    specialist = Path("models/vocal-events.npz")
    if specialist.exists():
        pkg.copy(specialist, expected=VOCAL_EVENTS, weight=True)
        pkg.copy(
            Path("models/licenses/VocalSound-CC-BY-SA-4.0.txt"),
            "licenses/VocalSound-CC-BY-SA-4.0.txt",
            expected=VOCAL_TERMS,
        )
    for name in OPTIONAL_MODELS:
        src = Path("models", name)
        if src.exists():
            pkg.copy(src, weight=True)
    for src in sorted(Path("models").glob("needle*.onnx")):
        if re.fullmatch(r"needle[a-zA-Z0-9_-]*\.onnx", src.name):
            pkg.copy(src, weight=True)
    if PEOPLE_DIR.exists():
        if PEOPLE_DIR.is_symlink() or not PEOPLE_DIR.is_dir():
            raise ValueError("invalid people model directory")
        for name, sha in PEOPLE_FILES.items():
            src = PEOPLE_DIR / name
            pkg.copy(src, "models/people/" + name, expected=sha, weight=True)
    if Path("models/smalltalk.npz").is_file():
        pkg.copy(Path("data/smalltalk_lines.tsv"))
    if Path("models/answer_match.npz").is_file():
        pkg.copy(Path("data/answers.tsv"))
        pkg.copy(Path("data/answer_evidence.tsv"))
    if Path("models/windows_help.npz").is_file():
        pkg.copy(Path("data/windows_help.tsv"))
        pkg.copy(Path("data/windows_help_sources.json"))
        if Path("models/help_context.npz").is_file():
            pkg.copy(Path("data/windows_help_stories.tsv"))
    if Path("data/sight_route.json").is_file():
        pkg.copy(Path("data/sight_route.json"))
    folder = Path("data/arc")
    if folder.is_symlink():
        raise ValueError("unexpected ARC symlink")
    if folder.is_dir():
        for f in sorted(folder.iterdir()):
            if not re.fullmatch(r"[a-f0-9]{8}\.json", f.name):
                continue
            regular(f)
            if f.stat().st_size > 1 << 20:
                raise ValueError("ARC grid file too large")
            data = f.read_bytes()
            if not valid_arc(json.loads(data)):
                raise ValueError("unexpected ARC grid format")
            pkg.source(f, expected=hashlib.sha256(data).hexdigest())
            pkg.write(f.as_posix(), data)
        notice = folder / "NOTICE.txt"
        if notice.exists() and any(k.startswith("data/arc/") for k in pkg.sources):
            pkg.copy(notice, expected=ARC_NOTICE)


def valid_arc(task):
    def grid(value):
        return (
            isinstance(value, list)
            and 1 <= len(value) <= 30
            and all(
                isinstance(row, list)
                and 1 <= len(row) <= 30
                and len(row) == len(value[0])
                and all(type(v) is int and 0 <= v <= 9 for v in row)
                for row in value
            )
        )

    return (
        isinstance(task, dict)
        and set(task) == {"train", "test"}
        and all(
            isinstance(pairs, list)
            and pairs
            and all(
                isinstance(pair, dict)
                and set(pair) == {"input", "output"}
                and all(map(grid, pair.values()))
                for pair in pairs
            )
            for pairs in task.values()
        )
    )


def license_file(pkg, name, text, expected):
    """Check bytes copied from a public license against its reviewed revision."""
    content = text.encode()
    if hashlib.sha256(content).hexdigest() != expected:
        raise ValueError(f"{name} differs from upstream")
    pkg.write("licenses/" + name, content)


def apache_text(runtime):
    # Standard Apache 2.0 template in the pinned OpenCV wheel.
    template = (runtime / "cv2/LICENSE-3RD-PARTY.txt").read_text("utf8")
    return template.partition("\n\n\n")[2].partition("\n----")[0].rstrip()


def attributed_mit(pkg, credit):
    text = (pkg.root / "gguf/llama/LICENSE").read_text("utf8").rstrip()
    return text.replace("Copyright (c) 2023-2026 The ggml authors", credit)


def model_licenses(pkg):
    """Ship terms and review sources offline, including the optional Lite upgrade."""
    apache = apache_text(pkg.root / "runtime")
    if any(name.startswith("data/arc/") for name in pkg.sources):
        license_file(
            pkg,
            "ARC-AGI-LICENSE.txt",
            "\n"
            + apache.replace(
                "Copyright [yyyy] [name of copyright owner]",
                "Copyright 2019 Francois Chollet.",
            ),
            "b3a161754ffc20840ccf92aec0fe464fbbcf42f14c22f78a3ec2e98fca3864ca",
        )
    license_file(
        pkg,
        "Apache-2.0.txt",
        apache,
        "43070e2d4e532684de521b885f385d0841030efa2b1a20bafb76133a5e1379c1",
    )
    qwen = "\n" + apache.replace(
        "Copyright [yyyy] [name of copyright owner]", "Copyright 2026 Alibaba Cloud"
    )
    license_file(
        pkg,
        "Qwen3.5-2B-LICENSE.txt",
        qwen.replace("\n", "\r\n"),
        "bbedc3fda3305820b977265f01b8619d87570a6739de3a5582c3464840f1e57a",
    )
    license_file(
        pkg,
        "Silero-VAD-LICENSE.txt",
        attributed_mit(pkg, "Copyright (c) 2020-present Silero Team"),
        "2e63e9a38b6e8fc0c7bc37ce174caca1862870856c6daf5697cfb785e925520b",
    )
    license_file(
        pkg,
        "RUAccent-LICENSE.txt",
        """Copyright 2026 Denis Petrov

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the “Software”), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED “AS IS”, WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
""",
        "5ccb796d1fa25aeec0cc7d3ada4915963cec3b7cacfa2cb39ce00c65761e7ad6",
    )
    # The two RuBERT cards specify MIT with no separate license file or year.
    pkg.write(
        "licenses/RuBERT-LICENSE.txt",
        attributed_mit(
            pkg,
            "RuBERT Tiny Turbo by sergeyzh, based on RuBERT Tiny2 by cointegrated.\n"
            "MIT as stated on the model cards. See Models-NOTICE.txt for sources.",
        ).encode(),
    )
    pkg.write(
        "licenses/Models-NOTICE.txt",
        b"""Shiro Windows model sources and changes

Apache License 2.0 (see Apache-2.0.txt)

T-One by T-Tech. Original ASR model and vocabulary, renamed.
https://huggingface.co/t-tech/T-one/tree/106f3b0b32a9e107eb613312e4ebc61ff3d53926

YAMNet by Google, ONNX conversion by zeropointnine. Model and event labels.
https://huggingface.co/zeropointnine/yamnet-onnx/tree/ac2ca3bd45d12ec1f19f1144205ea529b4e9dedf

PaddleOCR by PaddlePaddle, ONNX conversion by monkt. Detection, East Slavic
recognition and character dictionary, selected and renamed.
https://huggingface.co/monkt/paddleocr-onnx/tree/7b02d0a30a07ba2b92ad1ff5a8941ae2c633de65

Russian VITS multispeaker by utrobinmv. Adapted by Shiro with style
conditioning and separate ONNX exports say.onnx and wave.onnx.
https://huggingface.co/utrobinmv/tts_ru_free_hf_vits_low_multispeaker/tree/0e9a39581aac24f21487004f7e4f6c4c8c441de2

Qwen3.5-2B. Copyright 2026 Alibaba Cloud. See Qwen3.5-2B-LICENSE.txt.
Q4_K_M GGUF conversion by unsloth, optional for Lite, unmodified by Shiro.
https://huggingface.co/Qwen/Qwen3.5-2B/tree/15852e8c16360a2fea060d615a32b45270f8a8fc
https://huggingface.co/unsloth/Qwen3.5-2B-GGUF/tree/f6d5376be1edb4d416d56da11e5397a961aca8ae

OpenCorpora contributors, Russian lemmas, revision 417150.
https://opencorpora.org/dict.php   CC BY-SA 3.0
https://creativecommons.org/licenses/by-sa/3.0/
models/slot_words.tsv is separately distributed under CC BY-SA 3.0.
Modified via pymorphy3. Selected nominative given and geographical names,
sorted and deduplicated them, recorded the class and a RuBERT vocabulary flag.
Rebuild script at https://github.com/Nopass0/shiro/blob/main/bench/form_lexicon.py

MIT License (see the individual files)

Silero VAD, ONNX distribution by onnx-community. See Silero-VAD-LICENSE.txt.
Original speech activity graph renamed to vad.onnx.
https://huggingface.co/onnx-community/silero-vad/tree/e71cae966052b992a7eca6b17738916ce0eca4ec

RUAccent, Denis Petrov. See RUAccent-LICENSE.txt.
Stress dictionary converted to Shiro's compact lookup format.
https://huggingface.co/ruaccent/accentuator/tree/b78ae5ea1e62beaf138bed1865cd8c3b0b5ca855
https://github.com/Den4ikAI/ruaccent/blob/caf75df26501b2551a710529c3c8503c441f2c83/LICENSE

RuBERT Tiny Turbo by sergeyzh, based on RuBERT Tiny2 by cointegrated.
See RuBERT-LICENSE.txt. Shiro converted the encoder to ONNX and separated
the quantized token embedding table, scales and vocabulary.
https://huggingface.co/sergeyzh/rubert-tiny-turbo/tree/93769a3baad2b037e5c2e4312fccf6bcfe082bf1
https://huggingface.co/cointegrated/rubert-tiny2/tree/e8ed3b0c8bbf4fb6984c3de043bf7d2f4e5969ae

Shiro's personal fact reader reuses these RuBERT embeddings, modifies the encoder,
and adds mode, category and span heads. Training uses locally generated examples
and Russian controls from MASSIVE, FitzGerald et al., 2022, CC BY 4.0.
The controls were re-labelled as out-of-task examples and combined with Shiro data.
https://huggingface.co/datasets/AmazonScience/massive
https://creativecommons.org/licenses/by/4.0/

Shiro reader models use the shared RuBERT embeddings above. Modified encoder,
trained start/end projections, small document field classifier and quantization.
Training on Russian TyDi QA GoldP, Clark et al., 2020. Apache 2.0 annotations.
The source passages are from Wikipedia contributors (CC BY-SA 3.0).
No passages from the source corpus are included in this package.
https://github.com/google-research-datasets/tydiqa
https://creativecommons.org/licenses/by-sa/3.0/
""".replace(
            b"Original ASR model and vocabulary, renamed.",
            b"ASR model modified by Shiro. 137 MatMul projections use dynamic\n"
            b"quantization with 7-bit symmetric weights. Original vocabulary, renamed."
            if "converted/tone-cpu-q7.onnx" in pkg.sources
            else b"Original ASR model and vocabulary, renamed.",
        ),
    )


def nano_licenses(pkg, runtime):
    apache = apache_text(runtime)
    for project, year, expected in (
        (
            "MOSS-TTS-Nano",
            2026,
            "1dc6904a1959e039b44569c6a726a611f75287051284de1b6cc0dc7712b14d11",
        ),
        (
            "MOSS-Audio-Tokenizer",
            2025,
            "08af5a268e2223ebf492a30ef8c21a734a6faa1723af0d09a2027d60ed78ea24",
        ),
    ):
        content = apache.replace(
            "Copyright [yyyy] [name of copyright owner]",
            f"Copyright {year} OpenMOSS Team, Fudan University, SII and MOSI",
        )
        license_file(pkg, project + "-LICENSE.txt", content, expected)
    pkg.write(
        "licenses/Nano-NOTICE.txt",
        b"""Shiro Nano speech module. Apache License 2.0.

MOSS-TTS-Nano. Copyright 2026 OpenMOSS Team, Fudan University, SII and MOSI
https://github.com/OpenMOSS/MOSS-TTS-Nano/blob/dc75ef90620157bc73cd2950614c79b4eba3ee01/LICENSE
https://huggingface.co/OpenMOSS-Team/MOSS-TTS-Nano-100M/tree/06763950eac213fec40672af7aed85b025716a59
https://github.com/OpenMOSS/MOSS-TTS-Nano/issues/91#issuecomment-5104235585
Modifications by Shiro: adapted speech model and style conditioning, separated
global.onnx, local.onnx and tables.npz for local inference. The original
tokenizer.model is unmodified. SentencePiece 0.2.1 is used for inference.

MOSS-Audio-Tokenizer. Copyright 2025 OpenMOSS Team, Fudan University, SII and MOSI
https://github.com/OpenMOSS/MOSS-Audio-Tokenizer/blob/592d42ab750a7eb3142a187b4858db973bf0a4a4/LICENSE
https://huggingface.co/OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano-ONNX/tree/ceff0d0749bfb3fa2d61149794ec6feef0d1e1ae
Modifications by Shiro: streaming decoder adapted to mono 16 kHz, with
the inference graph and weights exported as codec16.onnx.

See MOSS-TTS-Nano-LICENSE.txt and MOSS-Audio-Tokenizer-LICENSE.txt.
The model licenses do not establish rights to any particular person's voice
or additional reference data. Review the selected synthetic reference in
tables.npz separately. No original demo WAVs or built-in voice bank included.
""",
    )


def add_voice_files(pkg, folder, wheels, runtime):
    nano_files(pkg, folder)
    pkg.archive(wheels / SPM, "wheels/" + SPM, RUNTIME[SPM], "runtime/", wheel_file)
    nano_licenses(pkg, runtime)


def rust_licenses(pkg):
    """Read notices from local, checksum-verified crates for this Windows target."""
    home = Path(os.environ.get("CARGO_HOME", Path.home() / ".cargo"))
    cargo = shutil.which("cargo") or home / "bin" / (
        "cargo.exe" if os.name == "nt" else "cargo"
    )
    pkg.source(Path("Cargo.toml"))
    pkg.source(Path("Cargo.lock"))
    crates = tomllib.loads(Path("Cargo.lock").read_text("utf8"))["package"]
    sums = {
        p["name"] + "-" + p["version"]: p["checksum"] for p in crates if "checksum" in p
    }
    tree = subprocess.check_output(
        [
            cargo,
            "tree",
            "--locked",
            "--offline",
            "--target",
            TARGET,
            "--edges",
            "normal",
            "--prefix",
            "none",
            "--format",
            "{p}|{l}",
        ],
        encoding="utf8",
        env={**os.environ, "CARGO_BUILD_JOBS": "1", "CARGO_TERM_COLOR": "never"},
    )
    items = {}
    for line in tree.splitlines()[1:]:
        # This path-only crate is part of the application. All of its external
        # dependencies still occur as individual registry entries in the tree.
        chase = Path("integrations/chase")
        if line == f"shiro-chase v1.1.0 ({chase.resolve()})|":
            pkg.source(chase / "Cargo.toml")
            continue
        match = re.fullmatch(
            r"([\w-]+) v([^ ]+?)(?: \(proc-macro\))?\|(.+?)(?: \(\*\))?", line
        )
        if not match:
            raise ValueError("unrecognized Cargo tree entry")
        name, version, license_id = match.groups()
        items[name + "-" + version] = license_id
    if not items:
        raise ValueError("missing Cargo dependencies")
    notices, missing = {}, []
    for name in sorted(items):
        filename = name + ".crate"
        archive = next(
            (home / "registry/cache").glob("index.crates.io-*/" + filename), None
        )
        if archive is None:
            raise FileNotFoundError("missing local Cargo archive: " + filename)
        pkg.source(archive, "crates/" + filename, sums[name])
        found = False
        with tarfile.open(archive, "r:gz") as crate:
            for item in crate:
                p = PurePosixPath(item.name)
                if not item.isfile() or not re.search(
                    r"licen[cs]e|copyright|notice|^(UFL|OFL|Hack-Regular)\.txt$",
                    p.name,
                    re.IGNORECASE,
                ):
                    continue
                if item.size > 1 << 20:
                    raise ValueError("unexpectedly large license notice")
                text = crate.extractfile(item).read().decode("utf8").strip()
                notices.setdefault(text, set()).add(name)
                found = True
        if not found:
            missing.append(name)
    lines = ["Cargo tree for " + TARGET, ""] + [
        f"{k}   {v}" for k, v in sorted(items.items())
    ]
    # The workspace license is missing from a few individual crate archives.
    # These revisions come from their .cargo_vcs_info.json files.
    cozy = {"cozy-chess-0.3.4", "cozy-chess-types-0.2.2"}
    if cozy.intersection(missing):
        license_file(
            pkg,
            "cozy-chess-LICENSE.txt",
            attributed_mit(pkg, "Copyright (c) 2021 analog-hors"),
            "c842e98d11e9c162fd785d273ecf0fdde064d3d01472861ac59ffe0242e02c56",
        )
        lines.extend(
            [
                "",
                "cozy-chess and cozy-chess-types: see cozy-chess-LICENSE.txt.",
                "https://github.com/analog-hors/cozy-chess/blob/1d8a04d1510071931132ce11e988ced0d41807c8/LICENSE",
            ]
        )
    if "clipboard-win-5.5.1" in missing:
        license_file(
            pkg,
            "clipboard-win-LICENSE.txt",
            """Boost Software License - Version 1.0 - August 17th, 2003

Permission is hereby granted, free of charge, to any person or organization
obtaining a copy of the software and accompanying documentation covered by
this license (the "Software") to use, reproduce, display, distribute,
execute, and transmit the Software, and to prepare derivative works of the
Software, and to permit third-parties to whom the Software is furnished to
do so, all subject to the following:

The copyright notices in the Software and this entire statement, including
the above license grant, this restriction and the following disclaimer,
must be included in all copies of the Software, in whole or in part, and
all derivative works of the Software, unless such copies or derivative
works are solely in the form of machine-executable object code generated by
a source language processor.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE, TITLE AND NON-INFRINGEMENT. IN NO EVENT
SHALL THE COPYRIGHT HOLDERS OR ANYONE DISTRIBUTING THE SOFTWARE BE LIABLE
FOR ANY DAMAGES OR OTHER LIABILITY, WHETHER IN CONTRACT, TORT OR OTHERWISE,
ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
DEALINGS IN THE SOFTWARE.
""",
            "c9bff75738922193e67fa726fa225535870d2aa1059f91452c411736284ad566",
        )
        lines.extend(
            [
                "",
                "clipboard-win: see clipboard-win-LICENSE.txt.",
                "https://github.com/DoumanAsh/clipboard-win/blob/f5c82a7986ab40b61fc11969cdc10a243e73c175/LICENSE",
            ]
        )
    for name in missing:
        if name in cozy or name == "clipboard-win-5.5.1":
            continue
        if "Apache-2.0" not in items[name].split(" OR "):
            raise ValueError("review missing Cargo license for " + name)
        lines.append(name + ": Apache 2.0 option, see Apache-2.0.txt.")
    for text, names in notices.items():
        lines.extend(["", "=== " + ", ".join(sorted(names)) + " ===", "", text])
    pkg.write("licenses/Rust.txt", ("\n".join(lines) + "\n").encode())


def notices(pkg, nano, lite):
    pkg.copy(Path("assets/fonts/OFL-Noto.txt"), "licenses/OFL-Noto.txt")
    pkg.copy(Path("SOURCES.md"), "licenses/SOURCES.md")
    model_licenses(pkg)
    rust_licenses(pkg)
    text = """Shiro for Windows x64

Each component retains its own terms. Preserve the relevant notices,
licenses and attribution when sharing a build.

Runtime
* Embedded CPython 3.12.10, path configuration adjusted. See runtime/LICENSE.txt.
* NumPy 2.2.6 and its bundled libraries. See runtime/numpy-2.2.6.dist-info/LICENSE.txt.
* Microsoft ONNX Runtime 1.24.4. See runtime/onnxruntime/LICENSE and ThirdPartyNotices.txt.
* OpenCV headless 4.12.0.88. See runtime/cv2/LICENSE*.txt, including Apache 2.0.
* Hugging Face Tokenizers 0.22.2, Apache 2.0.
* ggml-org/llama.cpp b13702, Windows x64 CPU and Vulkan libraries, MIT.
  See gguf/llama/LICENSE and LICENSE-LLVM-OpenMP for the OpenMP runtime.
* Shiro.exe embeds Noto Sans. See licenses/OFL-Noto.txt and licenses/Rust.txt
  for notices for Rust libraries and other embedded fonts.
* See licenses/Apache-2.0.txt for the Apache 2.0 license.

Data and models
* See licenses/SOURCES.md for datasets and attribution including CC BY material.
* See licenses/Models-NOTICE.txt for model revisions, changes, attribution and
  the MIT and Apache 2.0 licenses. This includes the optional Lite GGUF.
* Source hashes in SOURCES.json establish file integrity only. Check rights
  to trained voice adaptations, acoustic references and prepared voice clips
  separately before distribution.
"""
    text += "\nShiro\n"
    root_licenses = [
        Path(name)
        for name in ("LICENSE", "LICENSE.txt", "LICENSE.md")
        if Path(name).is_file()
    ]
    for path in root_licenses:
        pkg.copy(path)
        text += f"* See {path.name} for Shiro's own license terms.\n"
    if not root_licenses:
        text += (
            "* No license for the original Shiro code was supplied. Third-party\n"
            "  licenses apply only to their respective components.\n"
        )
    if "models/vocal-events.npz" in pkg.paths:
        text += (
            "* Shiro's vocal-events.npz sound classifier is distributed under CC BY-SA 4.0.\n"
            "  It uses features of VocalSound, Yuan Gong, Jin Yu and James Glass, 2022,\n"
            "  https://github.com/YuanGongND/vocalsound , CC BY-SA 4.0. See\n"
            "  licenses/VocalSound-CC-BY-SA-4.0.txt. Additional feature sources include\n"
            "  ESC-10 (K. Piczak and credited contributors), Google FLEURS and DEMAND\n"
            "  (J. Thiemann, N. Ito and E. Vincent). See licenses/SOURCES.md for credits and changes.\n"
        )
    if "base/mel/vocos.onnx" in pkg.paths:
        text += (
            "* Shiro streaming speech. Adapted local speech predictor and "
            "Vocos mel-24kHz, ONNX conversion. See licenses/Vocos-MIT.txt.\n"
        )
    # Compiled into the Rust binary, including installations without office practice.
    pkg.copy(
        Path("models/licenses/Office-Inflect-CC-BY-SA-3.0.txt"),
        "licenses/Office-Inflect-CC-BY-SA-3.0.txt",
    )
    pkg.copy(
        Path("models/licenses/Office-Order-CC-BY-SA-4.0.txt"),
        "licenses/Office-Order-CC-BY-SA-4.0.txt",
    )
    text += (
        "* The Office Inflect weights embedded in Shiro.exe use OpenCorpora. "
        "See licenses/Office-Inflect-CC-BY-SA-3.0.txt for attribution and terms.\n"
        "* The Office Order weights embedded in Shiro.exe use UD Russian GSD. "
        "See licenses/Office-Order-CC-BY-SA-4.0.txt for attribution and terms.\n"
    )
    if "models/reader_prose.onnx" in pkg.paths:
        pkg.copy(Path("models/licenses/Reader-MIT.txt"), "licenses/Reader-MIT.txt")
        text += (
            "* Shiro Prose uses modified Den4ikAI/rubert-tiny-squad weights. "
            "See licenses/Reader-MIT.txt.\n"
        )
    if Path("models/licenses/VPT-MIT.txt").is_file():
        pkg.copy(Path("models/licenses/VPT-MIT.txt"), "licenses/VPT-MIT.txt")
        text += (
            "* Shiro Motion uses VPT demonstrations, see licenses/VPT-MIT.txt. "
            "Minecraft is the intellectual property of Microsoft. "
            "The VPT license grants no rights in Minecraft.\n"
        )
    if "shiroblocks.exe" in pkg.paths:
        text += "* ShiroBlocks.exe is a Shiro practice application.\n"
    if "shironeedle.exe" in pkg.paths:
        text += "* ShiroNeedle.exe is a Shiro practice application.\n"
    if "practice/shirochase/shirochase.exe" in pkg.paths:
        text += (
            "* ShiroChase.exe 1.1 is a standalone Shiro practice application. "
            "Use it to demonstrate a movement pace. Voice commands are in "
            "the main Shiro client under Islands, Beacons. "
            "See practice/ShiroChase/START.txt and practice/ShiroChase/notices/.\n"
        )
    if "practice/shiroprism/shiroprism.exe" in pkg.paths:
        version = {
            PRISM_SHA: "1.0",
            PRISM_COAST_SHA: "1.1",
            PRISM_LESSON_SHA: "1.2",
        }[pkg.sources["ShiroPrism.zip"]]
        text += (
            f"* ShiroPrism.exe {version} compares two local RGB controllers. "
            "Dry corridor movement adapted from prismarine-physics 1.11.1, "
            "MIT, Copyright (c) 2020 PrismarineJS. "
            "See practice/ShiroPrism/START.txt and "
            "practice/ShiroPrism/notices/Prismarine-Physics-MIT.txt.\n"
        )
    if "practice/credits.txt" in pkg.paths:
        text += "* Practice images and attribution: see practice/CREDITS.txt.\n"
    if "vc-runtime/msvcp140.dll" in pkg.sources:
        text += "* App-local Microsoft Visual C++ runtime libraries. Microsoft terms apply.\n"
    else:
        text += (
            "* Install the Microsoft Visual C++ v14 Redistributable x64 if needed.\n"
        )
    if not lite:
        text += "* Qwen/Qwen3.5-2B, Q4_K_M conversion by unsloth/Qwen3.5-2B-GGUF.\n"
    if nano:
        text += "* OpenMOSS Nano and SentencePiece. See licenses/Nano-NOTICE.txt.\n"
    if "models/people/notice.txt" in pkg.paths:
        text += "* YuNet, SFace and CAM++. See models/people/NOTICE.txt and adjacent licenses.\n"
    if "licenses/arc-agi-license.txt" in pkg.paths:
        text += (
            "* ARC-AGI training subset. Copyright 2019 Francois Chollet.\n"
            "  https://github.com/fchollet/ARC-AGI/tree/master/data/training\n"
            "  Selection by Shiro. See licenses/ARC-AGI-LICENSE.txt.\n"
        )
        if "data/arc/notice.txt" in pkg.paths:
            text += "  See data/arc/NOTICE.txt for the selected training tasks.\n"
    pkg.write("NOTICE.txt", text.encode())


def inventory(root):
    if root.is_symlink() or not root.is_dir():
        raise ValueError("expected an unpacked Shiro directory")
    result = {}
    for entry in root.rglob("*"):
        if entry.is_symlink() or entry.is_junction():
            raise ValueError(f"link in package: {entry.name}")
        if entry.is_dir():
            continue
        regular(entry)
        name = safe_name(entry.relative_to(root).as_posix())
        if name != SUMS:
            result[name] = digest(entry)
    return result


def checksums(files):
    if len({name.casefold() for name in files}) != len(files):
        raise ValueError("ambiguous filenames on Windows")
    return "".join(f"{files[n]}  {n}\n" for n in sorted(files)).encode()


def overlay_sums(path, actual, original):
    """Verify an individually installed voice add-on without replacing the base lock."""
    if NANO_SUMS not in actual:
        return b""
    del actual[NANO_SUMS]
    manifest = (path / NANO_SUMS).read_bytes()
    entries = {}
    for row in manifest.decode("utf8").splitlines():
        name = safe_name(row.partition("  ")[2])
        if name not in actual:
            raise ValueError("missing Nano add-on file")
        entries[name] = actual.pop(name)
    if manifest != checksums(entries) or NANO_INPUTS not in entries:
        raise ValueError("Nano add-on SHA-256 mismatch")
    if any("base/nano/" + name not in entries for name in NANO_CORE):
        raise ValueError("incomplete Nano add-on")
    data = json.loads((path / NANO_INPUTS).read_text("utf8"))
    if (
        not isinstance(data, dict)
        or data.get("base_sha256") != hashlib.sha256(original).hexdigest()
    ):
        raise ValueError("Nano add-on does not match the original package")
    return manifest


def verify(path, expected=None):
    """Verify the file set without extracting a ZIP or trusting manifest paths."""
    if path.is_dir():
        actual = inventory(path)
        sums = (path / SUMS).read_bytes()
        ident = hashlib.sha256(sums + overlay_sums(path, actual, sums)).hexdigest()
        if expected and ident != expected.lower():
            raise ValueError("package SHA-256 mismatch")
        # A Lite installation can be upgraded with exactly the pinned GGUF.
        # It never accepts a different optional file or an augmented ZIP.
        optional = "gguf/" + GGUF
        if actual.get(optional) == GGUF_SHA and INPUTS in actual:
            meta = json.loads((path / INPUTS).read_text("utf8"))
            if (
                isinstance(meta, dict)
                and meta.get("lite")
                and meta.get("optional_gguf")
                == {
                    "path": optional,
                    "sha256": GGUF_SHA,
                }
            ):
                del actual[optional]
    else:
        regular(path)
        ident = digest(path)
        if expected and ident != expected.lower():
            raise ValueError("package SHA-256 mismatch")
        actual, sums = {}, None
        with zipfile.ZipFile(path) as z:
            for item in z.infolist():
                if (
                    not item.filename.startswith("Shiro/")
                    or item.is_dir()
                    or stat.S_ISLNK(item.external_attr >> 16)
                ):
                    raise ValueError("unexpected member in portable ZIP")
                name = safe_name(item.filename[len("Shiro/") :])
                if name == SUMS and sums is None:
                    sums = z.read(item)
                elif name == SUMS or name in actual:
                    raise ValueError("duplicate ZIP entry")
                else:
                    with z.open(item) as stream:
                        actual[name] = hashlib.file_digest(stream, "sha256").hexdigest()
    if (
        not {INPUTS, "Shiro.exe", "runtime/python.exe", "shira/worker.py"}
        <= actual.keys()
    ):
        raise ValueError("incomplete portable package")
    if not sums or sums != checksums(actual):
        raise ValueError("package file list or SHA-256 mismatch")
    return ident


def add_nano(path, nano, wheels=WHEELS, expected=None):
    """Install only new files in a previously verified, unpacked package."""
    if not path.is_dir():
        raise ValueError("expected an unpacked portable directory")
    base = verify(path, expected)
    source = json.loads((path / INPUTS).read_text("utf8"))
    if (
        source.get("nano")
        or (path / NANO_SUMS).exists()
        or (path / "base/nano").exists()
    ):
        raise ValueError("Nano is already installed or the target folder is occupied")
    with tempfile.TemporaryDirectory(dir=path.parent, prefix=".shiro-nano-") as td:
        addon = Package(Path(td))
        addon.source(Path(__file__), "scripts/package_windows.py")
        for module in (f"shira/{name}.py" for name in NANO_MODULES):
            if not (path / module).is_file():
                addon.copy(Path(module))
        add_voice_files(addon, nano, wheels, path / "runtime")
        addon.write(
            NANO_INPUTS, as_json({"base_sha256": base, "inputs_sha256": addon.sources})
        )
        files = inventory(addon.root)
        addon.write(NANO_SUMS, checksums(files))
        order = sorted(files) + [NANO_SUMS]
        for name in order:
            if (path / name).exists():
                raise FileExistsError(f"refusing to replace {name}")
        installed = []
        created = []
        try:
            for name in order:
                dest = path / name
                for parent in reversed(dest.parents):
                    if not parent.exists():
                        parent.mkdir()
                        created.append(parent)
                # Reserve a new name before moving the fully verified file.
                # Staging is on the same volume, so this never copies weights twice.
                with dest.open("xb"):
                    installed.append(dest)
                (addon.root / name).replace(dest)
            return verify(path)
        except BaseException:
            for entry in reversed(installed):
                entry.unlink(missing_ok=True)
            for directory in reversed(created):
                if not any(directory.iterdir()):
                    directory.rmdir()
            raise


def portable_zip(root, archive):
    """Canonical order, timestamps and permissions. Never rewrite an existing ZIP."""
    if (
        archive.exists()
        or archive.is_symlink()
        or archive.resolve().is_relative_to(root.resolve())
    ):
        raise ValueError("ZIP must be new and outside the package")
    side = archive.with_name(archive.name + ".sha256")
    if side.exists() or side.is_symlink():
        raise FileExistsError(side)
    archive.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=archive.parent) as tmp:
        zipped = Path(tmp) / "Shiro.zip"
        with zipfile.ZipFile(zipped, "x") as z:
            for f in sorted(
                root.rglob("*"), key=lambda p: p.relative_to(root).as_posix()
            ):
                if f.is_dir():
                    continue
                regular(f)
                name = safe_name(f.relative_to(root).as_posix())
                info = zipfile.ZipInfo("Shiro/" + name, (1980, 1, 1, 0, 0, 0))
                info.create_system = 3
                info.external_attr = 0o100644 << 16
                info.file_size = f.stat().st_size
                info.compress_type = zipfile.ZIP_DEFLATED
                with f.open("rb") as src, z.open(info, "w") as dst:
                    shutil.copyfileobj(src, dst, 1 << 20)
        sha = verify(zipped)
        zipped.rename(archive)
        with side.open("xb") as s:
            s.write(f"{sha}  {archive.name}\n".encode())
    return sha


def check_exe(file, *, dll=False):
    regular(file)
    with file.open("rb") as f:
        dos = f.read(64)
        if dos[:2] != b"MZ":
            raise ValueError("expected PE32+ Windows binary")
        f.seek(int.from_bytes(dos[60:64], "little"))
        header = f.read(26)
        if header[:6] != b"PE\0\0\x64\x86" or header[24:26] != b"\x0b\x02":
            raise ValueError("expected x86-64 PE32+ executable")
        if bool(int.from_bytes(header[22:24], "little") & 0x2000) != dll:
            raise ValueError("unexpected EXE/DLL file type")
        f.seek(0)
        content = f.read()
        if dll:
            # A sanity check, not an Authenticode or license verification.
            if "Microsoft Corporation".encode("utf-16le") not in content:
                raise ValueError("use the original Microsoft x64 runtime files")
            return
        if any(key in content for key in (b"/workspace/", b"/home/", b"\\Users\\")):
            print(
                f"Warning: local build paths in {file.name}. Remap before release.",
                file=sys.stderr,
            )


def vc_runtime(pkg, folder):
    # Ship neither a generic DLL directory nor DLLs taken from a Wine prefix.
    for name in MSVCP:
        matches = [p for p in folder.iterdir() if p.name.lower() == name]
        if len(matches) != 1:
            raise ValueError(f"expected one Visual C++ x64 runtime file: {name}")
        check_exe(matches[0], dll=True)
        pkg.copy(matches[0], "runtime/" + name, key="vc-runtime/" + name)


def practice(pkg, blocks, assets, needle=None, chase=None, prism=None):
    # Each ZIP is pinned independently. Preserve notices and extract only
    # members under the application folder. Never scan neighbouring paths.
    prism_pin = PRISM_SHA
    if prism:
        regular(prism)
        actual = digest(prism)
        if actual in (PRISM_COAST_SHA, PRISM_LESSON_SHA):
            prism_pin = actual
    for source, stem, checksum in (
        (chase, "ShiroChase", CHASE_SHA),
        (prism, "ShiroPrism", prism_pin),
    ):
        if source:
            pkg.archive(
                source,
                stem + ".zip",
                checksum,
                "practice/",
                lambda name, prefix=stem + "/": name.startswith(prefix),
            )
            check_exe(pkg.root / "practice" / stem / (stem + ".exe"))
    for path, name in ((blocks, "ShiroBlocks.exe"), (needle, "ShiroNeedle.exe")):
        if path:
            check_exe(path)
            pkg.copy(path, name, key=name)
    if not assets:
        return
    if assets.is_symlink() or not assets.is_dir():
        raise ValueError("expected a practice photo directory")
    credits = assets / "CREDITS.txt"
    regular(credits)
    if credits.stat().st_size > 1 << 20 or not credits.read_text("utf-8-sig").strip():
        raise ValueError("expected UTF-8 practice credits")
    pkg.copy(credits, "practice/CREDITS.txt", key="practice/CREDITS.txt")
    pictures = sorted(
        f
        for f in assets.iterdir()
        if re.fullmatch(r"photo(?!00)\d{2}\.bmp", f.name, re.ASCII)
    )
    if not pictures:
        raise ValueError("missing practice photos (photo01.bmp, ...)")
    size = 288 * 288 * 3
    for src in pictures:
        regular(src)
        if src.stat().st_size != size + 54:
            raise ValueError("expected 288x288 RGB24 practice BMP")
        data = src.read_bytes()
        header = struct.unpack_from("<2sI4xIIiiHHII", data)
        if (
            header[:5] != (b"BM", size + 54, 54, 40, 288)
            or abs(header[5]) != 288
            or header[6:9] != (1, 24, 0)
            or header[9] not in (0, size)
        ):
            raise ValueError("unsupported practice BMP header")
        key = "practice/" + src.name
        pkg.source(src, key, hashlib.sha256(data).hexdigest())
        pkg.write(key, data)


def practice_guide(pkg, office):
    guide = Path("docs/START.txt")
    if guide.is_file():
        pkg.source(guide)
        body = guide.read_text("utf-8").replace("\n", "\r\n")
        pkg.write("START.txt", body.encode("utf-8-sig"))
    schedule = Path("data/agenda/example.txt")
    if schedule.is_file():
        pkg.source(schedule)
        records = schedule.read_text("utf-8").replace("\n", "\r\n")
        pkg.write("Расписание.txt", records.encode("utf-8"))
    if office:
        # Only authored examples. Never glob personal or RunOffice work folders.
        pkg.source(Path("bench/office_start.py"))
        pkg.source(Path("bench/fixtures/office/statement.png"))
        from bench.office_start import check_all, materials

        examples = materials()
        check_all(examples)
        for name, data in examples.items():
            pkg.write("PracticeOffice/" + name, data)


def assemble(
    pkg,
    exe,
    wheels,
    lite,
    nano,
    vc,
    blocks,
    assets,
    needle=None,
    mel=None,
    office=False,
    compact_asr=None,
    chase=None,
    prism=None,
):
    check_exe(exe)
    pkg.source(Path(__file__), "scripts/package_windows.py")
    pkg.copy(exe, "Shiro.exe", key="Shiro.exe")
    practice(pkg, blocks, assets, needle, chase, prism)
    modules(pkg, nano)
    pkg.copy(Path("data/dialogue.tsv"))
    gestures(pkg)
    for name in MODELS:
        pkg.copy(Path("models") / name, weight=True)
    optional_files(pkg)
    if office:
        runpy.run_path("integrations/office/package.py")["pack"](pkg)
    for folder, pins in ((".local/models", BASE), ("runs/timbre", TIMBRE)):
        for name, sha in pins.items():
            if name == "tone.onnx" and compact_asr is not None:
                # The optional conversion may live on a different volume.
                pkg.copy(
                    compact_asr,
                    "base/tone.onnx",
                    expected=COMPACT_ASR,
                    key="converted/tone-cpu-q7.onnx",
                )
            else:
                pkg.copy(Path(folder, name), "base/" + name, expected=sha, weight=True)
    if mel:
        live_voice(pkg, mel)
    runtime(pkg, wheels)
    if nano:
        add_voice_files(pkg, nano, wheels, pkg.root / "runtime")
    if vc:
        vc_runtime(pkg, vc)
    engine(pkg, lite)
    practice_guide(pkg, office)
    notices(pkg, nano, lite)
    return as_json(
        {
            "format": 1,
            "target": TARGET,
            "lite": lite,
            "nano": bool(nano),
            "mel": bool(mel),
            "office": bool(office),
            "compact_asr": compact_asr is not None,
            "app_local_msvcp": bool(vc),
            "blocks": bool(blocks),
            "blocks_assets": bool(assets),
            "needle": bool(needle),
            "chase": bool(chase),
            "prism": bool(prism),
            "inputs_sha256": pkg.sources,
            "optional_gguf": {"path": "gguf/" + GGUF, "sha256": GGUF_SHA}
            if lite
            else None,
        }
    )


def build(
    output,
    *,
    exe=EXE,
    wheels=WHEELS,
    lite=False,
    nano=None,
    mel=None,
    office=False,
    compact_asr=None,
    vc=None,
    blocks=None,
    blocks_assets=None,
    needle=None,
    chase=None,
    prism=None,
    test_links=False,
    locked=None,
    archive=None,
):
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"choose a new output directory: {output}")
    if test_links and (
        archive or not output.resolve().is_relative_to(Path("runs").resolve())
    ):
        raise ValueError("test hardlinks require a new runs/ subdirectory and no ZIP")
    if archive and archive.resolve().is_relative_to(output.resolve()):
        raise ValueError("ZIP must be outside the output directory")
    output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".shiro-build-") as tmp:
        pkg = Package(Path(tmp) / "Shiro", test_links)
        manifest = assemble(
            pkg,
            exe,
            wheels,
            lite,
            nano,
            vc,
            blocks,
            blocks_assets,
            needle,
            mel,
            office,
            compact_asr,
            chase=chase,
            prism=prism,
        )
        if locked and locked.read_bytes() != manifest:
            raise ValueError("source lock differs from these inputs or build options")
        pkg.write(INPUTS, manifest)
        pkg.write(SUMS, checksums(inventory(pkg.root)))
        result = verify(pkg.root)
        if archive:
            print("ZIP SHA-256", portable_zip(pkg.root, archive))
        pkg.root.rename(output)
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--output", type=Path, help="new directory, with Shiro.exe at its root"
    )
    mode.add_argument("--verify", type=Path, help="verify a generated directory or ZIP")
    mode.add_argument(
        "--add-nano", type=Path, help="add speech to a verified, unpacked base package"
    )
    p.add_argument(
        "--sha256", help="trusted SHA-256 of the ZIP or directory SHA256SUMS"
    )
    p.add_argument("--exe", type=Path, default=EXE)
    p.add_argument("--wheels", type=Path, default=WHEELS)
    p.add_argument(
        "--compact-asr", type=Path, help="verified Q7 output of scripts.tone_cpu"
    )
    p.add_argument(
        "--office",
        action="store_true",
        help="include local browser practice and RunOffice.cmd",
    )
    p.add_argument("--blocks", type=Path, help="include the optional ShiroBlocks.exe")
    p.add_argument("--needle", type=Path, help="include the optional ShiroNeedle.exe")
    p.add_argument(
        "--chase",
        type=Path,
        help="include the reviewed Shiro-Chase-1.1-Windows-x64.zip",
    )
    p.add_argument(
        "--prism",
        type=Path,
        help="include the reviewed Shiro-Prism-1.2-Windows-x64.zip or version 1.0 or 1.1",
    )
    p.add_argument(
        "--blocks-assets",
        type=Path,
        help="include curated 288x288 BMPs with CREDITS.txt",
    )
    p.add_argument(
        "--vc-runtime",
        type=Path,
        help="licensed app-local Visual C++ x64 CRT directory",
    )
    p.add_argument(
        "--mel", type=Path, help="include the pinned Shiro streaming voice and Vocos"
    )
    p.add_argument("--lite", action="store_true", help="leave out the 2B GGUF")
    p.add_argument(
        "--nano",
        type=Path,
        help="include a curated local Nano export and SentencePiece",
    )
    p.add_argument(
        "--test-links", action="store_true", help="hardlink large weights in runs/ only"
    )
    p.add_argument(
        "--locked",
        type=Path,
        help="require the exact inputs of a previous SOURCES.json",
    )
    p.add_argument(
        "--zip", type=Path, help="add an independent ZIP and .sha256 sidecar"
    )
    a = p.parse_args(argv)
    try:
        if a.compact_asr and (a.add_nano or a.verify):
            p.error("--compact-asr requires --output")
        if a.office and (a.add_nano or a.verify):
            p.error("--office requires --output")
        if a.mel and (a.add_nano or a.verify):
            p.error("--mel requires --output")
        if a.verify:
            if (
                a.zip
                or a.nano
                or a.blocks
                or a.blocks_assets
                or a.needle
                or a.chase
                or a.prism
                or a.vc_runtime
                or a.test_links
                or a.lite
                or a.locked
                or a.exe != EXE
                or a.wheels != WHEELS
            ):
                p.error("use --verify with --sha256 only")
            print("Verified SHA-256", verify(a.verify, a.sha256))
            return
        if a.add_nano:
            if (
                not a.nano
                or a.zip
                or a.blocks
                or a.blocks_assets
                or a.needle
                or a.chase
                or a.prism
                or a.vc_runtime
                or a.test_links
                or a.lite
                or a.locked
                or a.exe != EXE
            ):
                p.error(
                    "use --add-nano DIR with --nano DIR and optionally --wheels or --sha256"
                )
            print("Combined SHA-256", add_nano(a.add_nano, a.nano, a.wheels, a.sha256))
            return
        if a.sha256:
            p.error("--sha256 requires --verify or --add-nano")
        if not a.vc_runtime:
            print(
                "Windows requires the Microsoft Visual C++ v14 Redistributable x64.",
                file=sys.stderr,
            )
        if a.nano:
            print(
                "OpenMOSS licenses and change notices included. Check voice reference rights.",
                file=sys.stderr,
            )
        if a.test_links:
            print(
                "Test only. Linked weights share storage with originals. Do not modify.",
                file=sys.stderr,
            )
        result = build(
            a.output,
            exe=a.exe,
            wheels=a.wheels,
            lite=a.lite,
            nano=a.nano,
            mel=a.mel,
            office=a.office,
            compact_asr=a.compact_asr,
            vc=a.vc_runtime,
            blocks=a.blocks,
            blocks_assets=a.blocks_assets,
            needle=a.needle,
            chase=a.chase,
            prism=a.prism,
            test_links=a.test_links,
            locked=a.locked,
            archive=a.zip,
        )
        print("SHA256SUMS SHA-256", result)
    except (
        OSError,
        ValueError,
        zipfile.BadZipFile,
        subprocess.CalledProcessError,
    ) as e:
        p.error(str(e))


if __name__ == "__main__":
    main()

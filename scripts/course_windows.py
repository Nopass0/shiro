"""Build the portable x64 Win32 exercise with Rust + LLVM MinGW. No downloads."""

from __future__ import annotations

import argparse
import hashlib
import shutil
import struct
import subprocess
import tempfile
import zipfile
from collections.abc import Callable
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "integrations/course"
BINARY = "ShiroGates31.exe"
TARGET = "x86_64-pc-windows-gnullvm"
RECOVERY = "475427c7d9bba122565299b6981ccac5e073ecab4f4c833ba67c2a6b087ef2f1"
STRIDE = "e7a35547bf911dc3b7829c1d223a0cbfe6a9c7f5e71d614f86cd34678b04ab22"
MODEL = "44c212dd12b7c38d6f662c4ac871bdedea135cb57762591d76cc385b857f0f26"


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def glyph(size: int) -> bytes:
    """A turquoise gate over a coral take-off strip, matching our own renderer."""
    def symbol(a: float, b: float, background: int) -> int:
        if 10 <= a < 54 and 45 <= b < 53:
            return 0xFFFF957D
        if abs(a - 32) <= 9 and 22 + abs(a - 32) <= b < 29 + abs(a - 32):
            return 0xFFF2F6F9
        if 12 <= a < 52 and 10 <= b < 50 and (a < 19 or a >= 45 or b < 17):
            return 0xFF51E4BD
        return background

    return icon_dib(size, symbol)


def icon_dib(size: int, symbol: Callable[[float, float, int], int]) -> bytes:
    dib = bytearray()
    mask = bytearray()
    for y in reversed(range(size)):
        line = 0
        for x in range(size):
            a, b = 64 * (x + 0.5) / size, 64 * (y + 0.5) / size
            corner = max(0, abs(a - 32) - 19) ** 2 + max(0, abs(b - 32) - 19) ** 2
            color = symbol(a, b, 0 if corner > 121 else 0xFF0E1823)
            dib.extend(struct.pack("<I", color))
            line = line * 2 + (color == 0)
        stride = (size + 31) // 32 * 4
        mask.extend((line << (8 * stride - size)).to_bytes(stride, "big"))
    return struct.pack("<IIIHHIIIIII", 40, size, 2 * size, 1, 32, 0, len(dib), 0, 0, 0, 0) + dib + mask


def resource(tmp: Path, glyph_fn=glyph, *, name="Shiro Gates", version="3.1.0",
             binary=BINARY, description="Shiro Gates - local 3D training course") -> Path:
    sizes = (16, 24, 32, 48, 64)
    icon = bytearray(struct.pack("<HHH", 0, 1, len(sizes)))
    data = bytearray()
    for size in sizes:
        block = glyph_fn(size)
        offset = 6 + 16 * len(sizes) + len(data)
        icon.extend(struct.pack("<BBBBHHII", size, size, 0, 0, 1, 32, len(block), offset))
        data.extend(block)
    (tmp / "gates.ico").write_bytes(icon + data)
    version_words = version.replace(".", ",") + ",0"
    (tmp / "app.rc").write_text(f'''1 ICON "gates.ico"
1 VERSIONINFO
 FILEVERSION {version_words}
 PRODUCTVERSION {version_words}
 FILEOS 0x40004
 FILETYPE 1
BEGIN
 BLOCK "StringFileInfo"
 BEGIN
  BLOCK "040904b0"
  BEGIN
   VALUE "FileDescription", "{description}"
   VALUE "FileVersion", "{version}"
   VALUE "ProductName", "{name}"
   VALUE "ProductVersion", "{version}"
   VALUE "OriginalFilename", "{binary}"
  END
 END
 BLOCK "VarFileInfo"
 BEGIN
  VALUE "Translation", 0x409, 1200
 END
END
''', encoding="ascii")
    subprocess.run(["x86_64-w64-mingw32-windres", "app.rc", "-O", "coff", "-o", "app.o"], cwd=tmp, check=True)
    return tmp / "app.o"


def verify(exe: Path) -> None:
    pe = exe.read_bytes()
    base = struct.unpack_from("<I", pe, 60)[0]
    if (pe[:2] != b"MZ" or pe[base:base+6] != b"PE\0\0\x64\x86"
            or struct.unpack_from("<H", pe, base + 24 + 68)[0] != 2):
        raise ValueError("Not an AMD64 Windows GUI application")
    report = subprocess.check_output(["llvm-readobj", "--coff-imports", exe], text=True)
    dlls = {line.split("Name: ", 1)[1].lower() for line in report.splitlines() if line.startswith("  Name: ")}
    required = {"kernel32.dll", "user32.dll", "gdi32.dll"}
    unexpected = {dll for dll in dlls - required - {"ntdll.dll", "bcryptprimitives.dll"}
                  if not dll.startswith(("api-ms-win-core-", "api-ms-win-crt-"))}
    if required - dlls or unexpected:
        raise ValueError(f"Unexpected Win32 import set: {sorted(dlls)}")
    for name in ("SendInput", "GetAsyncKeyState", "GetDesktopWindow", "GetWindowDC", "BitBlt"):
        if "Symbol: " + name + " " in report:
            raise ValueError(f"Unexpected interactive import {name}")


def payload(tmp: Path) -> dict[str, bytes]:
    if sha((ROOT / "models/motion/course.bin").read_bytes()) != MODEL:
        raise ValueError("Model does not match the locked benchmark")
    if sha((ROOT / "models/motion/stride.bin").read_bytes()) != STRIDE:
        raise ValueError("Unexpected sparse-policy weights")
    if sha((ROOT / "models/motion/recovery.bin").read_bytes()) != RECOVERY:
        raise ValueError("Unexpected visual recovery weights")
    return compile_win32(tmp, "integrations/course", BINARY, resource(tmp))


def compile_win32(tmp: Path, source: str, binary: str, obj: Path, *, tempo: bool = False, coast: bool = False, lesson: bool = False) -> dict[str, bytes]:
    if lesson and not coast:
        raise ValueError("Prism lessons require the lateral policy")
    if coast and (tempo or source != "integrations/prism"):
        raise ValueError("Unexpected Prism exercise")
    executable = tmp / binary
    subprocess.run([
        "rustc", "--edition=2021", "--target", TARGET, "-Clinker=x86_64-w64-mingw32-clang",
        "-Copt-level=3", "-Ccodegen-units=1", "-Ctarget-cpu=x86-64", "-Cpanic=abort", "-Cstrip=symbols",
        "-Clink-arg=-Wl,--no-insert-timestamp", f"-Clink-arg={obj}",
        f"--remap-path-prefix={ROOT}=.", f"--remap-path-prefix={Path.home()}=/rust",
        *(["--cfg", 'feature="tempo"'] if tempo else []),
        *(["--cfg", "prism_coast"] if coast else []),
        *(["--cfg", "prism_lesson"] if lesson else []),
        f"{source}/src/main.rs", "-o", executable,
    ], cwd=ROOT, check=True)
    verify(executable)
    rust = Path(subprocess.check_output(["rustc", "--print", "sysroot"], text=True).strip()) / "share/doc/rust"
    mingw = Path(shutil.which("x86_64-w64-mingw32-clang")).parent.parent
    guide = "LESSON.txt" if lesson else "TEMPO.txt" if tempo else "COAST.txt" if coast else "START.txt"
    files = {
        binary: executable.read_bytes(),
        "START.txt": (ROOT / source / guide).read_text(encoding="utf-8").replace("\n", "\r\n").encode("utf-8-sig"),
        "notices/Rust-COPYRIGHT-library.html": (rust / "COPYRIGHT-library.html").read_bytes(),
        "notices/LLVM-LICENSE.txt": (mingw / "LICENSE.TXT").read_bytes(),
        "notices/COPYING.MinGW-w64-runtime.txt": (SRC / "COPYING.MinGW-w64-runtime.txt").read_bytes(),
    }
    for p in sorted((rust / "licenses").glob("*.txt")):
        files["notices/licenses/" + p.name] = p.read_bytes()
    if "notices/licenses/MIT.txt" not in files:
        raise ValueError("Missing Rust library notices")
    files["CHECKSUMS.txt"] = "".join(f"{sha(data)}  {path}\r\n" for path, data in sorted(files.items())).encode("ascii")
    return files


def build(dest: Path, prepare=payload, *, binary=BINARY) -> None:
    prefix = Path(binary).stem + "/"
    checksum = dest.with_suffix(".zip.sha256")
    if dest.suffix != ".zip" or dest.exists() or checksum.exists():
        raise ValueError("Specify a new .zip path")
    with tempfile.TemporaryDirectory(prefix="shiro-gates-") as d:
        files = prepare(Path(d))
    with zipfile.ZipFile(dest, "x") as archive:
        for name, data in sorted(files.items()):
            item = zipfile.ZipInfo(prefix + name, (2026, 12, 30, 0, 0, 0))
            item.external_attr = 0o100644 << 16
            archive.writestr(item, data, zipfile.ZIP_DEFLATED, compresslevel=9)
    with zipfile.ZipFile(dest) as archive:
        if archive.testzip() or len(archive.namelist()) != len(files):
            raise ValueError("Archive failed validation")
        if any(archive.read(prefix + k) != v for k, v in files.items()):
            raise ValueError("Archive payload mismatch")
    line = f"{sha(dest.read_bytes())}  {dest.name}\n"
    with checksum.open("x", encoding="ascii") as out:
        out.write(line)
    print(line.strip())
    print(f"{sha(files[binary])}  {binary} ({len(files[binary])} bytes)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("zip", type=Path, help="New archive path")
    build(parser.parse_args().zip)

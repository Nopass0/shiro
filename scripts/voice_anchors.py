"""Build a private, alignment-checked supplement from original Sound performances.

No student or F5 speech, screen recordings or spontaneous microphone data here.
The pre-approved selection and the saved single-voice WAV files are required.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from scipy.signal import resample_poly

from bench.voice_continuity import Timbre, fbank, mono, unit
from scripts.acoustic_extend import clip, reviewed
from scripts.flow_dataset import EVAL, PROBE, UNSEEN, forms
from scripts.prepare_voice import OMIT
from scripts.speech_shards import Check, pack, process
from shira.mel_align import Aligner
from shira.ru_front import RussianFront
from shira.russian_flow import Voc


def accepted(folder, archive):
    with zipfile.ZipFile(archive) as z:
        manifest = json.loads(z.read("manifest.json"))
    for r in manifest:
        if not r["id"].startswith("studio-") or r["id"] in OMIT:
            continue
        name, i = r["id"].rsplit("-", 1)
        yield name, int(i), r["split"], ("", "joy", "calm")[r.get("style", 0)]
    for r in reviewed():
        kind = ("", "joy", "calm", "playful")[r["style"]]
        yield (
            r["source"],
            r["row"],
            ("train" if r["split"] == "train" else "valid"),
            kind,
        )


def speaker_center(takes, identity):
    refs = [
        identity(x) for k, x in takes.items() if k[0] == "pick04" and k[2] == "train"
    ]
    return unit(np.mean(refs, axis=0))


def run(a):
    torch.set_num_threads(a.threads)
    front = RussianFront(Path(".local/models/accent.bin"))
    model = Voc(Path("data/raw/f5"))
    aligner = Aligner(device="cpu")
    asr = Check(Path(".local/models"), a.threads)
    cam = Timbre(Path("data/raw/camp.onnx"))
    blocked = set(map(forms, EVAL + UNSEEN + PROBE))
    # Playback comparisons, also excluded even if they originated in the prompts.
    blocked.update(
        map(
            forms,
            [
                "Давай я сначала расскажу, как это работает, а потом мы вместе всё проверим.",
                "Подожди, а если эти две поменять местами? О, так гораздо лучше!",
                "Слушай, я тут, кажется, кое-что нашла!",
                "Ну пожалуйста, дай мне ещё одну попытку!",
                "Вот теперь я вижу, где ошиблась. Смотри, этот кусочек сюда вообще не подходит.",
                "Привет, я Широ. А тебя как зовут?",
            ],
        )
    )
    stat = Counter()
    takes = {}
    for name, i, split, kind in accepted(a.folder, a.archive):
        x, t = clip(a.folder, name, i)
        s = front.stress(t)
        if forms(t) in blocked or len(s) > 144 or len(x) > 479000 or "шира" in forms(t):
            stat["reserved_or_length"] += 1
            continue
        blocked.add(forms(t))
        takes[name, i, split, kind, t, s] = resample_poly(x.mean(1), 1, 2)

    def embed(x):
        return cam.embed(fbank(mono(x, 24000)))

    center = speaker_center(takes, embed)
    keep = []
    jobs = []
    for (name, i, split, kind, t, s), x in takes.items():
        sim = float(embed(x) @ center)
        if sim < a.similarity:
            stat["timbre"] += 1
            continue
        x *= min(0.82 / np.abs(x).max(), 0.097 / np.sqrt((x**2).mean()))
        row = {
            "id": hashlib.sha256((name + ":" + str(i)).encode()).hexdigest()[:16],
            "text": t,
            "stress": s,
            "split": split,
            "delivery": kind,
            "cos": round(sim, 4),
        }
        y = model.condition(torch.from_numpy(x)).numpy()
        jobs.append((row, y, x))
    jobs.sort(key=lambda r: len(r[2]))
    print("selected", len(jobs), stat, flush=True)
    for j in range(0, len(jobs), 8):
        rs, mel, waves = zip(*jobs[j : j + 8])
        width = max(map(len, waves))
        heard = asr([np.pad(x, (0, width - len(x))) for x in waves])
        keep.extend(process(rs, mel, waves, heard, a.cer, aligner, a.align, stat))
    stat["kept"] = len(keep)
    a.out.mkdir(parents=True, exist_ok=True)
    path = a.out / "mel00000.npz"
    digest = pack(path, keep, dict(stat))
    report = {
        "filter": {"cos_min": a.similarity, "cer": a.cer, "alignment": a.align},
        "counts": dict(stat),
        "seconds": round(sum(r["length"] for r in keep) / 93.75, 2),
        "style": dict(Counter(r["delivery"] or "neutral" for r in keep)),
        "split": dict(Counter(r["split"] for r in keep)),
        "shards": {path.name: {"hash": digest, "size": path.stat().st_size}},
    }
    (a.out / "dataset.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--archive", type=Path, default=Path("data/raw/voice2/voice.zip"))
    p.add_argument("--out", type=Path, default=Path("runs/pod/anchors"))
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--cer", type=float, default=0.06)
    p.add_argument("--align", type=float, default=0.58)
    p.add_argument("--similarity", type=float, default=0.52)
    run(p.parse_args())

"""Короткие ответы по событиям. Кнопки и OCR никогда не ждут генерацию голоса."""

from __future__ import annotations

import hashlib
import queue
import threading
import wave
from pathlib import Path

from .voice import FIXTURES, ID, SAMPLES, samples

WORDS = {k: (mode, text) for k, mode, text in SAMPLES[2:]}


def live_speaker(base):
    from shira.mel_sampler import DesktopVoice

    speaker = DesktopVoice(base, threads=1)
    if speaker.identity != ID or speaker.sample_rate != 24000:
        raise ValueError("Для потоковой проверки нужна локальная cl15")
    return speaker


class Narrator:
    """Очередь на один сеанс. Пишет только в новый каталог лаборатории.

    Без ключа --play не открывает звуковое устройство. Для обычной проверки
    Windows реплики уже подготовлены. Параметр --live-voice включает синтез
    с чистого листа и запись реальных моментов готовности порций по 24 кГц.
    """

    def __init__(self, out, clock, trace, *, speaker=None, play=False):
        self.out = Path(out)
        self.clock = clock
        self.log = trace["feedback"] = []
        self.speaker = speaker
        self.play = play
        self.todo = queue.Queue(maxsize=16)
        self.error = None
        self.interrupted = threading.Event()
        self.thread = threading.Thread(
            target=self.worker, name="office-voice", daemon=True
        )

    def __enter__(self):
        self.thread.start()
        return self.announce

    def __exit__(self, *exc):
        if exc[0] is not None and str(exc[1]) == "cancelled":
            self.interrupted.set()
        self.todo.put_nowait(None)
        self.thread.join(45)
        if self.thread.is_alive():
            self.interrupted.set()
            raise TimeoutError("Зависла озвучка")
        if self.error is not None and exc[0] is None:
            raise self.error

    def announce(self, event):
        mode, text = WORDS[event]
        item = {
            "event": event,
            "text": text,
            "mode": mode,
            "at_ms": self.clock(),
            "source": "cl15-live" if self.speaker is not None else "cl15-fixture",
            "device": False,
        }
        self.log.append(item)
        self.todo.put_nowait((len(self.log), item))

    def worker(self):
        try:
            while not self.interrupted.is_set():
                msg = self.todo.get()
                if msg is None:
                    break
                idx, item = msg
                item["begin_ms"] = self.clock()
                event = item["event"]
                if self.speaker is not None:
                    path = self.out / f"say-{idx}-{event}.wav"
                    item.update(chunks=[], file=path.name, rate=24000)
                    # Акустические кадры и вокодер вызываются только после
                    # обнаружения события. Предзаписанные WAV не читаются.
                    with path.open("xb") as stream, wave.open(stream, "wb") as wavefile:
                        wavefile.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
                        for samples_out in self.speaker.stream(
                            item["text"],
                            mode=item["mode"],
                            cancel=self.interrupted.is_set,
                            seed=213721 + idx,
                        ):
                            if self.interrupted.is_set():
                                break
                            block = samples_out.astype("<i2", copy=False)
                            if block.size:
                                item["chunks"].append([self.clock(), len(block)])
                                wavefile.writeframesraw(block.tobytes())
                    if not item["chunks"] and not self.interrupted.is_set():
                        raise RuntimeError("Пустой ответ голоса")
                else:
                    source = samples(event)
                    path = FIXTURES / (event + ".wav")
                    item.update(
                        chunks=[[self.clock(), len(source)]], file=path.name, rate=16000
                    )
                blob = path.read_bytes()
                item.update(
                    end_ms=self.clock(), sha256=hashlib.sha256(blob).hexdigest()
                )
                if self.play and not self.interrupted.is_set():
                    # Закрытый тест Windows. Никаких внешних аудиоустройств
                    # при стандартном прогоне на сервере или в Wine.
                    import winsound

                    winsound.PlaySound(
                        blob, winsound.SND_MEMORY | winsound.SND_NODEFAULT
                    )
                    item["device"] = True
        except (RuntimeError, ValueError, OSError, LookupError, TypeError) as exc:
            self.error = exc

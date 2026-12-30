"""Разрыв входа между диктовкой и новой, несвязанной командой."""

import queue
import threading

from shira.audio_worker import Audio
from shira.continuation import ChatPause


def test_full_asr_reports_exact_lost_turn_and_filters_delayed_transcript():
    worker = Audio.__new__(Audio)
    worker.pause_lock = threading.RLock()
    worker.pause = ChatPause()
    worker.listen_id = 19
    worker.support = False
    worker.race = 0
    worker.asr = queue.Queue(2)
    worker.scene = queue.Queue(2)
    events = []
    worker.emit = events.append

    class Front:
        serial = 34
        scene_epoch = 8

        def reset(self):
            self.serial += 1
            self.scene_epoch += 1

        def cancel(self):
            self.reset()
            worker.queue_asr(("reset", self.serial, None))

    worker.front = Front()
    worker.asr.put_nowait(("start", 34, "row"))
    worker.asr.put_nowait(("part", 34, None))
    worker.row = True
    worker.form = ("form", 3, ("имя",))
    worker.pointer = 4
    worker.queue_asr(("finish", 34, None))
    assert events == [
        {"event": "overrun", "part": "listening", "generation": 19, "id": 34}
    ]
    assert worker.asr.get_nowait() == ("reset", 35, None) and worker.asr.empty()
    assert not worker.row and not worker.pointer and worker.form is None
    worker.report({"event": "heard", "id": 34, "text": "Сверь сумму и возвраты"})
    assert len(events) == 1

    # В следующей сессии даже отложенный пересчёт старого кадра
    # не должен попасть в обычный диалог.
    worker.request({"cmd": "setup", "generation": 20})
    assert worker.asr.get_nowait() == ("reset", 36, None)
    assert worker.asr.get_nowait() == ("prime", 36, 20)
    worker.report({"event": "heard", "id": 34, "text": "Сверь сумму и возвраты"})
    assert len(events) == 1
    worker.front.serial += 1
    worker.queue_asr(("start", 37, None))
    assert worker.asr.get_nowait() == ("start", 37, None)
    worker.report({"event": "heard", "id": 37, "text": "Который сейчас час?"})
    assert events[1:] == [
        {"event": "heard", "id": 37, "text": "Который сейчас час?", "generation": 20}
    ]

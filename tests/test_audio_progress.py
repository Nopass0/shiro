"""Only program control receives packet acknowledgements. No PCM comes back."""

import base64
from types import SimpleNamespace

from shira.audio_worker import Audio
import numpy as np


def test_only_current_mic_stream_advances_the_playout_watermark():
    events = []
    data = []
    payload = base64.b64encode(np.zeros(512, dtype="<i2")).decode()
    fake = SimpleNamespace(
        listen_id=41,
        emit=events.append,
        front=SimpleNamespace(packet=lambda *args: data.append(args)),
        advance_pause=lambda: None,
    )
    for generation, source, seq, play in [
        (41, "desktop", 2, True),
        (43, "mic", 2, True),
        (41, "mic", 3, False),
        (41, "mic", 4, False),
        (41, "mic", 5, True),
        (41, "mic", None, True),
        (41, "mic", 0, True),
        (41, "mic", True, True),
        (41, "mic", 2**65, True),
    ]:
        Audio.request(
            fake,
            dict(
                cmd="frame",
                generation=generation,
                source=source,
                pcm=payload,
                sequence=seq,
                playing=play,
            ),
        )
    assert len(data) == 8
    assert events == [dict(event="mic_progress", generation=41, id=k) for k in [4, 5]]

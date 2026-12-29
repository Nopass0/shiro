import pytest

from bench.chat_movie import frames


def test_keep_frame_until_next_event(tmp_path):
    photos = [tmp_path / f"f{k:06}.png" for k in [0, 91, 119, 251]]
    for path in photos:
        path.touch()
    (tmp_path / "fresult.png").touch()
    assert list(frames(tmp_path, 281, 25)) == [
        photos[i] for i in [0, 0, 0, 2, 2, 2, 2, 3]
    ]
    photos[0].unlink()
    with pytest.raises(ValueError):
        list(frames(tmp_path, 280, 25))

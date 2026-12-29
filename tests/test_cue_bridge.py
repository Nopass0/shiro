"""Check every locally synthesised gesture across the Rust/Python boundary."""

import re
from pathlib import Path

from shira.mel_gestures import COMMANDS
from shira.vocal import CUES, vocal_request


def test_exact_rust_vocabulary_with_panels_and_synonyms():
    code = Path("src/studio.rs").read_text("utf8")
    commands = code.split("const NEURAL_CUES:")[1].split("= [")[1].split("];")[0]
    names = re.findall(r'"([a-z_]+)"', commands)
    assert sorted(names) == sorted(COMMANDS)
    panel = code.split("const SETS:")[1].split("];")[0]
    assert all(f'("{name}",' in panel for name in names)
    for name in names:
        assert name in {v[0] for v in CUES.values()}
        original = "whistle_low" if name == "woo" else name
        assert Path(f"assets/voice/{original}.wav").is_file()


def test_exact_command_is_not_a_substring():
    assert vocal_request("Широ, цокни два раза, пожалуйста")[1][0] == "clicks"
    assert vocal_request("Ши́ро, протяни ууу")[1][0] == "woo"
    assert vocal_request("Объясни, что значит слово «посвисти».") == (None, None)

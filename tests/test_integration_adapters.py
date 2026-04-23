from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

from src.integration.segment_extractor import extract_phone_segments
from src.integration.textgrid_parser import parse_textgrid, reference_phone_tokens


TEXTGRID = """File type = "ooTextFile"
Object class = "TextGrid"

xmin = 0
xmax = 0.4
tiers? <exists>
size = 2
item []:
    item [1]:
        class = "IntervalTier"
        name = "words"
        xmin = 0
        xmax = 0.4
        intervals: size = 1
        intervals [1]:
            xmin = 0
            xmax = 0.4
            text = "we"
    item [2]:
        class = "IntervalTier"
        name = "phones"
        xmin = 0
        xmax = 0.4
        intervals: size = 3
        intervals [1]:
            xmin = 0
            xmax = 0.1
            text = "w"
        intervals [2]:
            xmin = 0.1
            xmax = 0.3
            text = "iy"
        intervals [3]:
            xmin = 0.3
            xmax = 0.4
            text = "sil"
"""


def test_parse_textgrid_and_extract_phone_segments(tmp_path: Path) -> None:
    textgrid_path = tmp_path / "sample.TextGrid"
    textgrid_path.write_text(TEXTGRID, encoding="utf-8")

    sample_rate = 16000
    wav_path = tmp_path / "sample.wav"
    audio = np.zeros(int(sample_rate * 0.4), dtype=np.float32)
    sf.write(wav_path, audio, sample_rate)

    alignment = parse_textgrid(textgrid_path)
    assert reference_phone_tokens(alignment) == ["w", "iy"]
    assert alignment["phones"][0]["word"] == "we"
    assert alignment["phones"][2]["is_silence"] is True

    segments = extract_phone_segments(wav_path, alignment, tmp_path / "segments")
    assert segments[0]["segment_path"] is not None
    assert segments[1]["segment_path"] is not None
    assert segments[2]["segment_path"] is None

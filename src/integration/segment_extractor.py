"""Extract phone-level waveform slices from MFA phone boundaries."""
from __future__ import annotations

from pathlib import Path
import re
from typing import Any, Dict, List


class SegmentExtractionError(RuntimeError):
    """Raised when phone audio segments cannot be extracted."""


def _safe_label(label: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", label.strip())
    return cleaned.strip("._") or "phone"


def extract_phone_segments(
    wav_path: Path | str,
    alignment: Dict[str, Any],
    output_dir: Path | str,
    include_silence: bool = False,
    min_duration: float = 0.03,
) -> List[Dict[str, Any]]:
    """Write each phone interval to a WAV file and return enriched phone metadata."""
    try:
        import soundfile as sf
    except ImportError as exc:
        raise SegmentExtractionError("soundfile is required for segment extraction.") from exc

    wav_path = Path(wav_path).expanduser().resolve()
    output_dir = Path(output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    audio, sample_rate = sf.read(str(wav_path), always_2d=False)
    total_samples = len(audio)
    enriched: List[Dict[str, Any]] = []

    for phone in alignment.get("phones", []):
        phone_copy = dict(phone)
        if phone_copy.get("is_silence") and not include_silence:
            phone_copy["segment_path"] = None
            enriched.append(phone_copy)
            continue

        start = max(0.0, float(phone_copy["start"]))
        end = max(start, float(phone_copy["end"]))
        if end - start < min_duration:
            phone_copy["segment_path"] = None
            enriched.append(phone_copy)
            continue

        start_sample = max(0, min(total_samples, int(round(start * sample_rate))))
        end_sample = max(start_sample, min(total_samples, int(round(end * sample_rate))))
        if end_sample <= start_sample:
            phone_copy["segment_path"] = None
            enriched.append(phone_copy)
            continue

        label = _safe_label(str(phone_copy["label"]))
        segment_name = f"{int(phone_copy['index']):04d}_{label}_{start:.3f}_{end:.3f}.wav"
        segment_path = output_dir / segment_name
        sf.write(str(segment_path), audio[start_sample:end_sample], sample_rate)
        phone_copy["segment_path"] = str(segment_path)
        enriched.append(phone_copy)

    return enriched

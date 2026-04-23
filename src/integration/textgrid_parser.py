"""Parse MFA TextGrid output into structured word and phone alignment data."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

SILENCE_LABELS = {"", "<eps>", "sil", "sp", "spn", "silence"}


class TextGridParseError(RuntimeError):
    """Raised when a TextGrid cannot be parsed into MFA alignment data."""


def _round_time(value: float) -> float:
    return round(float(value), 6)


def _entry_parts(entry: Any) -> tuple[float, float, str]:
    """Return start, end, label for praatio entries and tuple-like entries."""
    start = getattr(entry, "start", None)
    end = getattr(entry, "end", None)
    label = getattr(entry, "label", None)
    if start is not None and end is not None:
        return float(start), float(end), "" if label is None else str(label)

    if len(entry) < 3:
        raise TextGridParseError(f"Unexpected interval entry: {entry!r}")
    return float(entry[0]), float(entry[1]), "" if entry[2] is None else str(entry[2])


def _intervals_from_tier(tier: Any) -> List[Dict[str, Any]]:
    intervals: List[Dict[str, Any]] = []
    for index, entry in enumerate(tier.entries):
        start, end, label = _entry_parts(entry)
        label = label.strip()
        intervals.append(
            {
                "index": index,
                "start": _round_time(start),
                "end": _round_time(end),
                "duration": _round_time(max(0.0, end - start)),
                "label": label,
            }
        )
    return intervals


def _select_tier_name(tier_names: Iterable[str], candidates: Sequence[str]) -> Optional[str]:
    names = list(tier_names)
    lower_to_name = {name.lower(): name for name in names}
    for candidate in candidates:
        if candidate.lower() in lower_to_name:
            return lower_to_name[candidate.lower()]
    for name in names:
        lowered = name.lower()
        if any(candidate.lower() in lowered for candidate in candidates):
            return name
    return None


def _is_silence(label: str) -> bool:
    return label.strip().lower() in SILENCE_LABELS


def _word_for_phone(phone: Dict[str, Any], words: Sequence[Dict[str, Any]]) -> tuple[Optional[str], Optional[int]]:
    midpoint = (phone["start"] + phone["end"]) / 2.0
    for word in words:
        if word["start"] <= midpoint <= word["end"] and not _is_silence(word["label"]):
            return word["label"], int(word["index"])
    return None, None


def parse_textgrid(
    textgrid_path: Path | str,
    phone_tier_candidates: Sequence[str] = ("phones", "phone"),
    word_tier_candidates: Sequence[str] = ("words", "word"),
) -> Dict[str, Any]:
    """Parse an MFA TextGrid into a compact JSON-serializable structure."""
    path = Path(textgrid_path).expanduser().resolve()
    if not path.exists():
        raise TextGridParseError(f"TextGrid not found: {path}")

    try:
        from praatio import textgrid
    except ImportError as exc:
        raise TextGridParseError("praatio is required to parse TextGrid files.") from exc

    tg = textgrid.openTextgrid(str(path), includeEmptyIntervals=True)
    tier_names = list(tg.tierNames)
    phone_tier_name = _select_tier_name(tier_names, phone_tier_candidates)
    word_tier_name = _select_tier_name(tier_names, word_tier_candidates)

    if phone_tier_name is None:
        raise TextGridParseError(
            f"Could not find a phone tier in {path}. Available tiers: {tier_names}"
        )

    words: List[Dict[str, Any]] = []
    if word_tier_name is not None:
        words = _intervals_from_tier(tg.getTier(word_tier_name))

    phones = _intervals_from_tier(tg.getTier(phone_tier_name))
    for phone in phones:
        word, word_index = _word_for_phone(phone, words)
        phone["word"] = word
        phone["word_index"] = word_index
        phone["is_silence"] = _is_silence(phone["label"])

    duration = max(
        [0.0]
        + [float(item["end"]) for item in words]
        + [float(item["end"]) for item in phones]
    )
    return {
        "textgrid_path": str(path),
        "duration": _round_time(duration),
        "tiers": {
            "word_tier": word_tier_name,
            "phone_tier": phone_tier_name,
            "available_tiers": tier_names,
        },
        "words": words,
        "phones": phones,
    }


def reference_phone_tokens(alignment: Dict[str, Any], include_silence: bool = False) -> List[str]:
    """Return MFA phone labels in TextGrid order."""
    phones = alignment.get("phones", [])
    return [
        str(phone["label"])
        for phone in phones
        if include_silence or not phone.get("is_silence", False)
    ]

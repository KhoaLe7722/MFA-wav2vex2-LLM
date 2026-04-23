"""Utilities for analyzing a single audio file."""
from __future__ import annotations

from pathlib import Path
import typing
import warnings

import librosa
import numpy as np
import soundfile as sf
from scipy.signal import find_peaks

EPSILON = np.finfo(float).eps


def _round_float(value: typing.Optional[float], digits: int = 3) -> typing.Optional[float]:
    """Round floats for JSON serialization."""
    if value is None:
        return None
    if isinstance(value, (np.floating, float, int, np.integer)):
        value = float(value)
    if np.isnan(value) or np.isinf(value):
        return None
    return round(float(value), digits)


def _segment_dict(start: float, end: float) -> typing.Dict[str, float]:
    """Serialize a segment with start, end, and duration."""
    return {
        "start_seconds": _round_float(start),
        "end_seconds": _round_float(end),
        "duration_seconds": _round_float(max(0.0, end - start)),
    }


def _complement_segments(
    speech_segments: typing.List[typing.Tuple[float, float]], total_duration: float
) -> typing.List[typing.Dict[str, float]]:
    """Compute silence segments from the complement of speech segments."""
    silence_segments = []
    current = 0.0
    for start, end in speech_segments:
        if start > current:
            silence_segments.append(_segment_dict(current, start))
        current = max(current, end)
    if current < total_duration:
        silence_segments.append(_segment_dict(current, total_duration))
    return silence_segments


def _filter_short_segments(
    segments: typing.List[typing.Dict[str, float]], min_duration: float
) -> typing.List[typing.Dict[str, float]]:
    """Drop short segments that are usually thresholding noise."""
    return [
        s
        for s in segments
        if s["duration_seconds"] is not None and s["duration_seconds"] >= min_duration
    ]


def _frame_mask_from_segments(
    frame_times: np.ndarray, segments: typing.List[typing.Dict[str, float]]
) -> np.ndarray:
    """Create a frame-level mask from serialized segments."""
    mask = np.zeros(frame_times.shape[0], dtype=bool)
    for segment in segments:
        start = segment["start_seconds"]
        end = segment["end_seconds"]
        mask |= np.logical_and(frame_times >= start, frame_times < end)
    return mask


def _safe_audio_info(file_path: Path) -> typing.Tuple[int, int, float]:
    """Load file metadata, falling back to librosa when soundfile cannot read the header."""
    try:
        info = sf.info(file_path)
        return info.samplerate, info.channels, float(info.duration)
    except RuntimeError:
        y, sr = librosa.load(file_path, sr=None, mono=False)
        channels = y.shape[0] if len(y.shape) > 1 else 1
        duration = librosa.get_duration(y=y, sr=sr)
        return sr, channels, float(duration)


def _estimate_syllable_rate(
    y: np.ndarray, sr: int, hop_length: int, speech_mask: np.ndarray
) -> typing.Tuple[int, typing.Optional[float]]:
    """Estimate syllabic rate from onset peaks in non-silent regions."""
    if y.size == 0 or not np.any(speech_mask):
        return 0, None
    onset_env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop_length)
    if onset_env.size == 0 or float(np.max(onset_env)) <= 0:
        return 0, None
    speech_mask = speech_mask[: onset_env.shape[0]]
    onset_env = onset_env.copy()
    onset_env[~speech_mask] = 0.0
    peak_scale = float(np.max(onset_env))
    if peak_scale <= 0:
        return 0, None
    onset_env /= peak_scale
    min_distance = max(1, int(0.12 * sr / hop_length))
    peaks, _ = find_peaks(onset_env, height=0.2, prominence=0.08, distance=min_distance)
    if peaks.size == 0:
        return 0, None
    speech_duration = float(np.sum(speech_mask) * hop_length / sr)
    if speech_duration <= 0:
        return int(peaks.size), None
    return int(peaks.size), float(peaks.size / speech_duration)


def analyze_audio_file(
    file_path: typing.Union[str, Path],
    silence_db_threshold: float = -35.0,
    min_silence_duration: float = 0.2,
    frame_length: int = 2048,
    hop_length: int = 512,
    min_pitch: float = 75.0,
    max_pitch: float = 500.0,
    include_segments: bool = False,
) -> typing.Dict[str, typing.Any]:
    """Analyze an audio file for timing, silence, energy, pitch, and speech rate."""
    file_path = Path(file_path).expanduser().resolve()
    sample_rate, channels, duration = _safe_audio_info(file_path)

    y, sr = librosa.load(file_path, sr=None, mono=True)
    if y.size == 0:
        raise ValueError(f"Audio file '{file_path}' does not contain any samples.")

    analysis_signal = y
    if analysis_signal.size < frame_length:
        analysis_signal = np.pad(analysis_signal, (0, frame_length - analysis_signal.size))

    speech_intervals = librosa.effects.split(
        analysis_signal,
        top_db=abs(silence_db_threshold),
        frame_length=frame_length,
        hop_length=hop_length,
    )
    speech_segments = [
        (float(start / sr), min(float(end / sr), duration))
        for start, end in speech_intervals
        if end > start
    ]
    silence_segments = _complement_segments(speech_segments, duration)
    silence_segments = _filter_short_segments(silence_segments, min_silence_duration)

    silence_duration = sum(s["duration_seconds"] or 0.0 for s in silence_segments)
    speech_duration = max(0.0, duration - silence_duration)
    speech_ratio = speech_duration / duration if duration else 0.0
    silence_ratio = silence_duration / duration if duration else 0.0

    rms = librosa.feature.rms(
        y=analysis_signal, frame_length=frame_length, hop_length=hop_length, center=True
    )[0]
    rms = rms[: max(1, int(np.ceil(y.size / hop_length)))]
    frame_times = librosa.frames_to_time(np.arange(rms.shape[0]), sr=sr, hop_length=hop_length)
    silence_mask = _frame_mask_from_segments(frame_times, silence_segments)
    speech_mask = ~silence_mask

    rms_dbfs = 20.0 * np.log10(np.maximum(rms, EPSILON))
    speech_rms = rms[speech_mask] if np.any(speech_mask) else rms
    speech_rms_dbfs = rms_dbfs[speech_mask] if np.any(speech_mask) else rms_dbfs

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        f0, voiced_flag, voiced_prob = librosa.pyin(
            analysis_signal,
            sr=sr,
            fmin=min_pitch,
            fmax=max_pitch,
            frame_length=frame_length,
            hop_length=hop_length,
        )

    voiced_values = f0[~np.isnan(f0)] if f0 is not None else np.array([])
    voiced_duration = 0.0
    voiced_ratio = 0.0
    if voiced_flag is not None and voiced_flag.size:
        voiced_duration = float(np.sum(voiced_flag) * hop_length / sr)
        voiced_ratio = voiced_duration / duration if duration else 0.0

    detected_syllables, syllables_per_second = _estimate_syllable_rate(
        analysis_signal, sr, hop_length, speech_mask
    )

    result: typing.Dict[str, typing.Any] = {
        "file_path": str(file_path),
        "sample_rate": int(sample_rate),
        "channels": int(channels),
        "duration_seconds": _round_float(duration),
        "timing": {
            "speech_duration_seconds": _round_float(speech_duration),
            "silence_duration_seconds": _round_float(silence_duration),
            "speech_ratio": _round_float(speech_ratio, 4),
            "silence_ratio": _round_float(silence_ratio, 4),
            "silence_segment_count": len(silence_segments),
            "longest_silence_seconds": _round_float(
                max((s["duration_seconds"] or 0.0 for s in silence_segments), default=0.0)
            ),
        },
        "energy": {
            "rms_mean": _round_float(np.mean(rms), 6),
            "rms_std": _round_float(np.std(rms), 6),
            "rms_peak": _round_float(np.max(rms), 6),
            "mean_dbfs": _round_float(np.mean(rms_dbfs)),
            "speech_mean_dbfs": _round_float(np.mean(speech_rms_dbfs)),
            "speech_peak_dbfs": _round_float(np.max(speech_rms_dbfs)),
        },
        "pitch": {
            "voiced_duration_seconds": _round_float(voiced_duration),
            "voiced_ratio": _round_float(voiced_ratio, 4),
            "mean_hz": _round_float(np.mean(voiced_values) if voiced_values.size else None),
            "median_hz": _round_float(np.median(voiced_values) if voiced_values.size else None),
            "std_hz": _round_float(np.std(voiced_values) if voiced_values.size else None),
            "min_hz": _round_float(np.min(voiced_values) if voiced_values.size else None),
            "max_hz": _round_float(np.max(voiced_values) if voiced_values.size else None),
            "mean_voicing_probability": _round_float(
                np.nanmean(voiced_prob) if voiced_prob is not None and voiced_prob.size else None
            ),
        },
        "speech_rate": {
            "estimated_syllables_per_second": _round_float(syllables_per_second),
            "estimated_syllables_per_minute": _round_float(
                syllables_per_second * 60.0 if syllables_per_second is not None else None
            ),
            "detected_syllable_peaks": detected_syllables,
            "estimate_note": "Approximate value derived from onset peaks over non-silent regions.",
        },
        "analysis_settings": {
            "silence_db_threshold": silence_db_threshold,
            "min_silence_duration_seconds": min_silence_duration,
            "frame_length": frame_length,
            "hop_length": hop_length,
            "pitch_range_hz": {"min": min_pitch, "max": max_pitch},
        },
    }
    if include_segments:
        result["silence_segments"] = silence_segments
    return result

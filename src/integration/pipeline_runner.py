"""Pipeline runner for MFA phone alignment plus wav2vec2 MDD inference."""
from __future__ import annotations

from dataclasses import dataclass
import json
import logging
import os
from pathlib import Path
import shutil
import subprocess
from typing import Any, Dict, Optional

from src.integration.mdd_adapter import MDDAdapter, MDDAdapterConfig
from src.integration.segment_extractor import extract_phone_segments
from src.integration.textgrid_parser import parse_textgrid

LOGGER = logging.getLogger(__name__)


class PipelineError(RuntimeError):
    """Raised when the integration pipeline fails."""


@dataclass
class PipelineConfig:
    """Configuration for one integrated pronunciation analysis run."""

    audio_path: Path
    transcript_path: Path
    output_dir: Path
    mfa_root: Path
    mdd_root: Path
    dictionary: str = "english_mfa"
    acoustic_model: str = "english_mfa"
    mfa_executable: Optional[Path] = None
    backend: str = "auto"
    language: str = "en-us"
    segment_strategy: str = "metadata"
    keep_intermediate: bool = True


def _read_transcript(path: Path) -> str:
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        raise PipelineError(f"Transcript file is empty: {path}")
    return text


def _find_mfa_executable(config: PipelineConfig) -> Path:
    if config.mfa_executable:
        return config.mfa_executable.expanduser().resolve()

    local_mfa = config.mfa_root / ".conda-env" / "Scripts" / "mfa.exe"
    if local_mfa.exists():
        return local_mfa.resolve()

    found = shutil.which("mfa")
    if found:
        return Path(found).resolve()

    raise PipelineError("Could not find the MFA executable. Pass --mfa-executable.")


def _resolve_model_argument(config: PipelineConfig, model_value: str, model_type: str) -> str:
    """Resolve model names to absolute paths when MFA runs with an isolated root."""
    path = Path(model_value).expanduser()
    if path.exists():
        return str(path.resolve())

    suffixes = {
        "dictionary": [".dict"],
        "acoustic": [".zip"],
    }[model_type]
    search_roots = [
        config.mfa_root / "outputs" / ".mfa_runtime" / "pretrained_models" / model_type,
        Path.home() / "Documents" / "MFA" / "pretrained_models" / model_type,
    ]
    for root in search_roots:
        for suffix in suffixes:
            candidate = root / f"{model_value}{suffix}"
            if candidate.exists():
                return str(candidate.resolve())
    return model_value


def _mfa_environment(config: PipelineConfig) -> Dict[str, str]:
    env = os.environ.copy()
    conda_env = config.mfa_root / ".conda-env"
    if conda_env.exists():
        extra_paths = [
            conda_env / "Library" / "bin",
            conda_env / "Scripts",
        ]
        env["PATH"] = os.pathsep.join(str(path) for path in extra_paths) + os.pathsep + env["PATH"]
    mfa_runtime_dir = config.mfa_root / "outputs" / ".mfa_runtime"
    mfa_runtime_dir.mkdir(parents=True, exist_ok=True)
    env["MFA_ROOT_DIR"] = str(mfa_runtime_dir.resolve())
    env.setdefault("MFA_PROFILE", "integration")
    return env


def _prepend_local_tool_paths(config: PipelineConfig) -> None:
    """Make local conda tools such as ffmpeg visible to in-process helpers."""
    conda_env = config.mfa_root / ".conda-env"
    if not conda_env.exists():
        return
    extra_paths = [
        conda_env / "Library" / "bin",
        conda_env / "Scripts",
    ]
    current_path = os.environ.get("PATH", "")
    os.environ["PATH"] = os.pathsep.join(str(path) for path in extra_paths) + os.pathsep + current_path


def _run_mfa_alignment(
    config: PipelineConfig,
    wav_path: Path,
    textgrid_path: Path,
) -> None:
    mfa_executable = _find_mfa_executable(config)
    dictionary_arg = _resolve_model_argument(config, config.dictionary, "dictionary")
    acoustic_arg = _resolve_model_argument(config, config.acoustic_model, "acoustic")
    command = [
        str(mfa_executable),
        "align_one",
        str(wav_path),
        str(config.transcript_path),
        dictionary_arg,
        acoustic_arg,
        str(textgrid_path),
        "--output_format",
        "long_textgrid",
        "--clean",
        "--overwrite",
        "--no_use_postgres",
    ]
    LOGGER.info("Running MFA alignment: %s", " ".join(command))
    result = subprocess.run(
        command,
        cwd=str(config.mfa_root),
        env=_mfa_environment(config),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise PipelineError(
            "MFA alignment failed.\nSTDOUT:\n"
            + result.stdout.strip()
            + "\nSTDERR:\n"
            + result.stderr.strip()
        )
    LOGGER.info("MFA alignment complete: %s", textgrid_path)


def _write_json(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def run_pipeline(config: PipelineConfig) -> Dict[str, Any]:
    """Run audio preparation, MFA alignment, TextGrid parsing, and MDD inference."""
    output_dir = config.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    audio_path = config.audio_path.expanduser().resolve()
    transcript_path = config.transcript_path.expanduser().resolve()
    if not audio_path.exists():
        raise PipelineError(f"Audio file not found: {audio_path}")
    if not transcript_path.exists():
        raise PipelineError(f"Transcript file not found: {transcript_path}")

    LOGGER.info("Stage 1/5: reading transcript")
    transcript = _read_transcript(transcript_path)

    LOGGER.info("Stage 2/5: preparing audio")
    _prepend_local_tool_paths(config)
    try:
        mdd_adapter = MDDAdapter(
            MDDAdapterConfig(
                mdd_root=config.mdd_root.expanduser().resolve(),
                backend=config.backend,
                language=config.language,
            )
        )
    except Exception as exc:
        raise PipelineError(f"MDD adapter initialization failed: {exc}") from exc
    try:
        wav_path = mdd_adapter.prepare_audio(audio_path, output_dir / "audio")
    except Exception as exc:
        raise PipelineError(f"Audio preparation failed: {exc}") from exc

    LOGGER.info("Stage 3/5: running MFA")
    textgrid_path = output_dir / "mfa" / f"{audio_path.stem}.TextGrid"
    textgrid_path.parent.mkdir(parents=True, exist_ok=True)
    _run_mfa_alignment(config, wav_path, textgrid_path)

    LOGGER.info("Stage 4/5: parsing TextGrid")
    alignment = parse_textgrid(textgrid_path)

    if config.segment_strategy == "slice":
        LOGGER.info("Stage 4b/5: extracting phone waveform segments")
        alignment["phones"] = extract_phone_segments(
            wav_path,
            alignment,
            output_dir / "segments",
            include_silence=False,
        )
    elif config.segment_strategy != "metadata":
        raise PipelineError("segment_strategy must be either 'metadata' or 'slice'.")

    LOGGER.info("Stage 5/5: running wav2vec2 MDD")
    try:
        mdd_result = mdd_adapter.infer_utterance(wav_path, transcript, alignment)
    except Exception as exc:
        raise PipelineError(f"wav2vec2 MDD inference failed: {exc}") from exc

    result = {
        "input": {
            "audio_path": str(audio_path),
            "transcript_path": str(transcript_path),
            "reference_transcript": transcript,
        },
        "configuration": {
            "dictionary": config.dictionary,
            "acoustic_model": config.acoustic_model,
            "backend": config.backend,
            "language": config.language,
            "segment_strategy": config.segment_strategy,
        },
        "artifacts": {
            "prepared_audio": str(wav_path),
            "textgrid": str(textgrid_path),
        },
        "mfa_alignment": alignment,
        "mdd": {
            "backend": mdd_result["backend"],
            "recorded_phoneme": mdd_result["recorded_phoneme"],
            "recorded_tokens": mdd_result["recorded_tokens"],
            "reference_tokens": mdd_result["reference_tokens"],
            "aligned_reference": mdd_result["aligned_reference"],
            "aligned_recorded": mdd_result["aligned_recorded"],
            "insertions": mdd_result["insertions"],
            "summary": mdd_result["summary"],
            "notes": mdd_result["notes"],
        },
        "phoneme_predictions": mdd_result["phone_predictions"],
    }

    result_path = output_dir / f"{audio_path.stem}_mfa_mdd_result.json"
    _write_json(result_path, result)
    result["artifacts"]["result_json"] = str(result_path)
    _write_json(result_path, result)
    LOGGER.info("Unified JSON written: %s", result_path)
    return result

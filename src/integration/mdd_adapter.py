"""Adapter around the existing wav2vec2 MDD CLI implementation."""
from __future__ import annotations

from dataclasses import dataclass
import importlib.util
import os
from pathlib import Path
from types import ModuleType
from typing import Any, Dict, List, Optional, Sequence


class MDDAdapterError(RuntimeError):
    """Raised when the wav2vec2 MDD adapter cannot run."""


@dataclass
class MDDAdapterConfig:
    """Runtime settings for the existing wav2vec2 MDD code."""

    mdd_root: Path
    backend: str = "auto"
    language: str = "en-us"
    modal_url: Optional[str] = None
    modal_token: Optional[str] = None
    hf_api_token: Optional[str] = None
    hf_api_model: Optional[str] = None
    local_model: Optional[str] = None


def load_mdd_module(mdd_root: Path | str) -> ModuleType:
    """Load the existing mdd_cli.py without requiring its folder to be importable."""
    root = Path(mdd_root).expanduser().resolve()
    module_path = root / "mdd_cli.py"
    if not module_path.exists():
        raise MDDAdapterError(f"Could not find mdd_cli.py in {root}")

    spec = importlib.util.spec_from_file_location("integrated_mdd_cli", module_path)
    if spec is None or spec.loader is None:
        raise MDDAdapterError(f"Could not import MDD module from {module_path}")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def tokenize_phoneme_sequence(value: str) -> List[str]:
    """Tokenize model phoneme text, preferring model-provided spaces."""
    value = value.strip()
    if not value:
        return []
    if " " in value:
        return [token for token in value.split() if token]
    return list(value)


def _run_config(module: ModuleType, config: MDDAdapterConfig, audio_path: Path, text: str) -> Any:
    dotenv_path = config.mdd_root / ".env"
    if hasattr(module, "load_dotenv"):
        module.load_dotenv(dotenv_path)

    return module.RunConfig(
        media=audio_path,
        text=text,
        backend=config.backend,
        output_dir=audio_path.parent,
        language=config.language,
        modal_url=config.modal_url or os.environ.get("MDD_MODAL_URL") or os.environ.get("MODAL_URL"),
        modal_token=config.modal_token
        or os.environ.get("MDD_MODAL_TOKEN")
        or os.environ.get("WHISPER_AUTH_TOKEN"),
        hf_api_token=config.hf_api_token or os.environ.get("HF_API_TOKEN"),
        hf_api_model=config.hf_api_model or module.DEFAULT_HF_API_MODEL,
        local_model=config.local_model or module.DEFAULT_LOCAL_MODEL,
        run_llm=False,
        groq_api_key=None,
        groq_model=module.DEFAULT_GROQ_MODEL,
    )


def _prediction_status(reference: str, recorded: str, gap_symbol: str = "_") -> str:
    if recorded == gap_symbol:
        return "deletion"
    if reference == recorded:
        return "correct"
    return "substitution"


class MDDAdapter:
    """Run utterance-level wav2vec2 MDD and align its output to MFA phone boundaries."""

    def __init__(self, config: MDDAdapterConfig):
        self.config = config
        self.module = load_mdd_module(config.mdd_root)

    def prepare_audio(self, media_path: Path | str, output_dir: Path | str) -> Path:
        """Reuse the MDD audio extraction/conversion helper."""
        media_path = Path(media_path).expanduser().resolve()
        output_dir = Path(output_dir).expanduser().resolve()
        output_dir.mkdir(parents=True, exist_ok=True)
        return Path(self.module.extract_audio(media_path, output_dir)).resolve()

    def infer_utterance(
        self,
        audio_path: Path | str,
        reference_text: str,
        mfa_alignment: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Run wav2vec2 inference and align recorded phones to MFA phone intervals."""
        audio_path = Path(audio_path).expanduser().resolve()
        run_config = _run_config(self.module, self.config, audio_path, reference_text)
        recorded_phoneme, backend = self.module.recognize_recorded_phoneme(audio_path, run_config)
        recorded_tokens = tokenize_phoneme_sequence(recorded_phoneme)

        reference_phones = [
            phone
            for phone in mfa_alignment.get("phones", [])
            if not phone.get("is_silence", False)
        ]
        reference_tokens = [str(phone["label"]) for phone in reference_phones]
        aligned_reference, aligned_recorded = self.module.needleman_wunsch(
            reference_tokens,
            recorded_tokens,
            match_score=1,
            mismatch_score=-1,
            gap_score=-1,
            gap_symbol="_",
        )

        phone_predictions: List[Dict[str, Any]] = []
        insertions: List[Dict[str, Any]] = []
        reference_index = -1
        for ref_phone, rec_phone in zip(aligned_reference, aligned_recorded):
            if ref_phone == "_":
                insertions.append(
                    {
                        "after_reference_index": reference_index,
                        "recorded_phone": rec_phone,
                        "status": "insertion",
                    }
                )
                continue

            reference_index += 1
            if reference_index >= len(reference_phones):
                continue
            interval = dict(reference_phones[reference_index])
            interval.update(
                {
                    "reference_phone": ref_phone,
                    "recorded_phone": None if rec_phone == "_" else rec_phone,
                    "prediction": _prediction_status(ref_phone, rec_phone),
                    "confidence": None,
                }
            )
            phone_predictions.append(interval)

        correct_count = sum(1 for item in phone_predictions if item["prediction"] == "correct")
        evaluated_count = len(phone_predictions)
        return {
            "backend": backend,
            "recorded_phoneme": recorded_phoneme,
            "recorded_tokens": recorded_tokens,
            "reference_tokens": reference_tokens,
            "aligned_reference": aligned_reference,
            "aligned_recorded": aligned_recorded,
            "phone_predictions": phone_predictions,
            "insertions": insertions,
            "summary": {
                "evaluated_phone_count": evaluated_count,
                "correct_phone_count": correct_count,
                "substitution_count": sum(
                    1 for item in phone_predictions if item["prediction"] == "substitution"
                ),
                "deletion_count": sum(
                    1 for item in phone_predictions if item["prediction"] == "deletion"
                ),
                "insertion_count": len(insertions),
                "phone_accuracy": round(correct_count / evaluated_count, 4)
                if evaluated_count
                else None,
            },
            "notes": [
                "Current wav2vec2 MDD code supports utterance-level phoneme inference.",
                "MFA phone boundaries are used as reference timing metadata for the unified output.",
            ],
        }

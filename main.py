"""CLI entry point for the MFA + wav2vec2 MDD integration pipeline."""
from __future__ import annotations

import argparse
import logging
from pathlib import Path
import sys

from src.integration.pipeline_runner import PipelineConfig, PipelineError, run_pipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run MFA alignment and wav2vec2 MDD pronunciation analysis."
    )
    parser.add_argument("--audio", required=True, help="Learner audio/video file.")
    parser.add_argument("--transcript", required=True, help="Reference transcript .txt file.")
    parser.add_argument(
        "--output-dir",
        default="outputs/integration",
        help="Directory for TextGrid, intermediate WAV, and unified JSON output.",
    )
    parser.add_argument(
        "--mfa-root",
        default=".",
        help="Path to the Montreal Forced Aligner repository/root folder.",
    )
    parser.add_argument(
        "--mdd-root",
        default="mispronunciation-detection-diagnosis-wav2vec2-and-llm",
        help="Path to the wav2vec2 MDD code folder containing mdd_cli.py.",
    )
    parser.add_argument("--dictionary", default="english_mfa", help="MFA dictionary model/path.")
    parser.add_argument("--acoustic-model", default="english_mfa", help="MFA acoustic model/path.")
    parser.add_argument("--mfa-executable", help="Optional path to mfa.exe or mfa.")
    parser.add_argument(
        "--backend",
        default="auto",
        choices=["auto", "modal", "hf-api", "local"],
        help="wav2vec2 MDD backend.",
    )
    parser.add_argument("--language", default="en-us", help="Language code for MDD settings.")
    parser.add_argument(
        "--segment-strategy",
        default="metadata",
        choices=["metadata", "slice"],
        help="Use MFA boundaries as metadata or also slice phone WAV files.",
    )
    parser.add_argument("--verbose", action="store_true", help="Enable debug logging.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    config = PipelineConfig(
        audio_path=Path(args.audio),
        transcript_path=Path(args.transcript),
        output_dir=Path(args.output_dir),
        mfa_root=Path(args.mfa_root),
        mdd_root=Path(args.mdd_root),
        dictionary=args.dictionary,
        acoustic_model=args.acoustic_model,
        mfa_executable=Path(args.mfa_executable) if args.mfa_executable else None,
        backend=args.backend,
        language=args.language,
        segment_strategy=args.segment_strategy,
    )

    try:
        result = run_pipeline(config)
    except PipelineError as exc:
        logging.error("%s", exc)
        return 1

    print(result["artifacts"]["result_json"])
    return 0


if __name__ == "__main__":
    sys.exit(main())

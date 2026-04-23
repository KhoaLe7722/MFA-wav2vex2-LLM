"""Command line function for analyzing a single audio file."""
from __future__ import annotations

import json
from pathlib import Path
import typing

import rich_click as click

from montreal_forced_aligner.audio_analysis import analyze_audio_file

__all__ = ["analyze_audio_cli"]


@click.command(
    name="analyze_audio",
    short_help="Analyze a single audio file for duration, silence, energy, pitch, and speech rate",
)
@click.argument(
    "sound_file_path",
    type=click.Path(exists=True, file_okay=True, dir_okay=False, path_type=Path),
)
@click.argument(
    "output_path",
    required=False,
    type=click.Path(file_okay=True, dir_okay=False, path_type=Path),
)
@click.option(
    "--silence_db_threshold",
    type=float,
    default=-35.0,
    show_default=True,
    help="Relative dB threshold used to detect silence.",
)
@click.option(
    "--min_silence_duration",
    type=float,
    default=0.2,
    show_default=True,
    help="Ignore silence segments shorter than this duration in seconds.",
)
@click.option(
    "--frame_length",
    type=int,
    default=2048,
    show_default=True,
    help="Analysis frame size in samples.",
)
@click.option(
    "--hop_length",
    type=int,
    default=512,
    show_default=True,
    help="Hop size in samples between analysis frames.",
)
@click.option(
    "--min_pitch",
    type=float,
    default=75.0,
    show_default=True,
    help="Minimum pitch in Hz for pitch tracking.",
)
@click.option(
    "--max_pitch",
    type=float,
    default=500.0,
    show_default=True,
    help="Maximum pitch in Hz for pitch tracking.",
)
@click.option(
    "--include_segments/--summary_only",
    default=False,
    show_default=True,
    help="Include detected silence segment ranges in the output JSON.",
)
@click.help_option("-h", "--help")
def analyze_audio_cli(**kwargs) -> None:
    """Analyze a single audio file and print or save a JSON summary."""
    sound_file_path: Path = kwargs["sound_file_path"]
    output_path: typing.Optional[Path] = kwargs.get("output_path")
    analysis = analyze_audio_file(
        file_path=sound_file_path,
        silence_db_threshold=kwargs["silence_db_threshold"],
        min_silence_duration=kwargs["min_silence_duration"],
        frame_length=kwargs["frame_length"],
        hop_length=kwargs["hop_length"],
        min_pitch=kwargs["min_pitch"],
        max_pitch=kwargs["max_pitch"],
        include_segments=kwargs["include_segments"],
    )
    output = json.dumps(analysis, indent=2, ensure_ascii=False)
    if output_path is None or str(output_path) == "-":
        click.echo(output)
        return
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(output, encoding="utf8")

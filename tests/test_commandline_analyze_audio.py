import json

import click.testing

from montreal_forced_aligner.command_line.mfa import mfa_cli


def test_analyze_audio_stdout(wav_dir, db_setup):
    command = [
        "analyze_audio",
        wav_dir.joinpath("mfa_michael.flac"),
    ]
    command = [str(x) for x in command]
    result = click.testing.CliRunner().invoke(mfa_cli, command, catch_exceptions=True)
    print(result.stdout)
    print(result.stderr)
    if result.exception:
        print(result.exc_info)
        raise result.exception
    assert result.exit_code == 0
    data = json.loads(result.stdout)
    assert data["duration_seconds"] > 0
    assert data["timing"]["speech_duration_seconds"] > 0
    assert data["energy"]["rms_peak"] > 0
    assert data["pitch"]["mean_hz"] is not None
    assert data["speech_rate"]["detected_syllable_peaks"] >= 0


def test_analyze_audio_output_file(wav_dir, generated_dir, db_setup):
    output_path = generated_dir.joinpath("audio_analysis.json")
    command = [
        "analyze_audio",
        wav_dir.joinpath("mfa_michael.flac"),
        output_path,
        "--include_segments",
    ]
    command = [str(x) for x in command]
    result = click.testing.CliRunner().invoke(mfa_cli, command, catch_exceptions=True)
    print(result.stdout)
    print(result.stderr)
    if result.exception:
        print(result.exc_info)
        raise result.exception
    assert result.exit_code == 0
    data = json.loads(output_path.read_text(encoding="utf8"))
    assert "silence_segments" in data
    assert data["analysis_settings"]["min_silence_duration_seconds"] == 0.2

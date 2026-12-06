"""Tests for the energy-based VAD service."""

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from src.config.settings import Settings
from src.services.vad_service import (
    InvalidAudioFormatError,
    VADConfiguration,
    VADService,
)


def create_standard_wav(
    output_path: Path,
    waveform: np.ndarray,
    *,
    sample_rate_hz: int = 16_000,
) -> Path:
    """Write a mono 16-bit PCM test WAV."""

    sf.write(
        str(output_path),
        waveform.astype(np.float32),
        sample_rate_hz,
        subtype="PCM_16",
    )

    return output_path


def create_tone(
    duration_seconds: float,
    *,
    sample_rate_hz: int = 16_000,
    frequency_hz: float = 440.0,
    amplitude: float = 0.4,
) -> np.ndarray:
    """Create a sine-wave test signal."""

    sample_count = int(
        duration_seconds
        * sample_rate_hz
    )

    time_values = (
        np.arange(
            sample_count,
            dtype=np.float32,
        )
        / sample_rate_hz
    )

    return (
        amplitude
        * np.sin(
            2
            * np.pi
            * frequency_hz
            * time_values
        )
    ).astype(np.float32)


@pytest.fixture
def settings(
    tmp_path: Path,
) -> Settings:
    return Settings(
        _env_file=None,
        jobs_directory=tmp_path / "jobs",
        reports_directory=tmp_path / "reports",
        logs_directory=tmp_path / "logs",
        min_usable_speech_seconds=1.0,
    )


@pytest.fixture
def service(
    settings: Settings,
) -> VADService:
    configuration = VADConfiguration(
        top_db=25.0,
        minimum_segment_duration_seconds=0.20,
        merge_gap_seconds=0.30,
    )

    return VADService(
        settings=settings,
        configuration=configuration,
    )


def test_detects_active_audio(
    service: VADService,
    tmp_path: Path,
) -> None:
    sample_rate_hz = 16_000

    silence = np.zeros(
        sample_rate_hz,
        dtype=np.float32,
    )

    tone = create_tone(
        2.0,
        sample_rate_hz=sample_rate_hz,
    )

    waveform = np.concatenate(
        [
            silence,
            tone,
            silence,
        ]
    )

    audio_path = create_standard_wav(
        tmp_path / "speech.wav",
        waveform,
        sample_rate_hz=sample_rate_hz,
    )

    result = service.analyze(
        audio_path
    )

    assert result.audio_quality.speech_detected
    assert len(result.segments) >= 1
    assert (
        result.audio_quality
        .usable_speech_seconds
        >= 1.8
    )
    assert (
        result.audio_quality
        .total_duration_seconds
        == pytest.approx(
            4.0,
            abs=0.1,
        )
    )


def test_silence_has_no_speech(
    service: VADService,
    tmp_path: Path,
) -> None:
    waveform = np.zeros(
        16_000 * 3,
        dtype=np.float32,
    )

    audio_path = create_standard_wav(
        tmp_path / "silence.wav",
        waveform,
    )

    result = service.analyze(
        audio_path
    )

    assert (
        result.audio_quality
        .speech_detected
        is False
    )
    assert (
        result.audio_quality
        .usable_speech_seconds
        == 0
    )
    assert result.segments == []
    assert (
        result.audio_quality
        .quality_label
        == "poor"
    )


def test_short_burst_is_removed(
    service: VADService,
    tmp_path: Path,
) -> None:
    silence = np.zeros(
        16_000,
        dtype=np.float32,
    )

    short_tone = create_tone(
        0.05
    )

    waveform = np.concatenate(
        [
            silence,
            short_tone,
            silence,
        ]
    )

    audio_path = create_standard_wav(
        tmp_path / "short_burst.wav",
        waveform,
    )

    result = service.analyze(
        audio_path
    )

    assert result.segments == []
    assert (
        result.audio_quality
        .speech_detected
        is False
    )


def test_nearby_regions_are_merged(
    service: VADService,
    tmp_path: Path,
) -> None:
    tone_one = create_tone(
        0.8
    )

    short_gap = np.zeros(
        int(
            16_000
            * 0.15
        ),
        dtype=np.float32,
    )

    tone_two = create_tone(
        0.8
    )

    waveform = np.concatenate(
        [
            np.zeros(
                8_000,
                dtype=np.float32,
            ),
            tone_one,
            short_gap,
            tone_two,
            np.zeros(
                8_000,
                dtype=np.float32,
            ),
        ]
    )

    audio_path = create_standard_wav(
        tmp_path / "merged.wav",
        waveform,
    )

    result = service.analyze(
        audio_path
    )

    assert len(result.segments) == 1
    assert (
        result.segments[0]
        .duration_seconds
        >= 1.6
    )


def test_long_gap_remains_separate(
    service: VADService,
    tmp_path: Path,
) -> None:
    tone_one = create_tone(
        0.8
    )

    long_gap = np.zeros(
        int(
            16_000
            * 0.8
        ),
        dtype=np.float32,
    )

    tone_two = create_tone(
        0.8
    )

    waveform = np.concatenate(
        [
            tone_one,
            long_gap,
            tone_two,
        ]
    )

    audio_path = create_standard_wav(
        tmp_path / "separate.wav",
        waveform,
    )

    result = service.analyze(
        audio_path
    )

    assert len(result.segments) == 2


def test_wrong_sample_rate_is_rejected(
    service: VADService,
    tmp_path: Path,
) -> None:
    waveform = create_tone(
        1.0,
        sample_rate_hz=44_100,
    )

    audio_path = create_standard_wav(
        tmp_path / "wrong_rate.wav",
        waveform,
        sample_rate_hz=44_100,
    )

    with pytest.raises(
        InvalidAudioFormatError
    ):
        service.analyze(
            audio_path
        )


def test_non_wav_input_is_rejected(
    service: VADService,
    tmp_path: Path,
) -> None:
    audio_path = (
        tmp_path
        / "audio.mp3"
    )

    audio_path.write_bytes(
        b"not an mp3"
    )

    with pytest.raises(
        InvalidAudioFormatError
    ):
        service.analyze(
            audio_path
        )


def test_clipping_is_detected(
    service: VADService,
    tmp_path: Path,
) -> None:
    waveform = np.ones(
        16_000 * 2,
        dtype=np.float32,
    )

    audio_path = create_standard_wav(
        tmp_path / "clipped.wav",
        waveform,
    )

    result = service.analyze(
        audio_path
    )

    assert (
        result.audio_quality
        .clipping_detected
    )
    assert (
        result.audio_quality
        .quality_label
        == "poor"
    )


def test_energy_metrics_are_generated(
    service: VADService,
    tmp_path: Path,
) -> None:
    waveform = create_tone(
        2.0,
        amplitude=0.25,
    )

    audio_path = create_standard_wav(
        tmp_path / "energy.wav",
        waveform,
    )

    result = service.analyze(
        audio_path
    )

    assert (
        result.audio_quality
        .average_rms_energy
        is not None
    )
    assert (
        result.audio_quality
        .average_rms_energy
        > 0
    )
    assert (
        result.audio_quality
        .peak_amplitude
        is not None
    )
    assert (
        0
        < result.audio_quality
        .peak_amplitude
        <= 1
    )


def test_segment_ids_are_sequential(
    service: VADService,
    tmp_path: Path,
) -> None:
    tone = create_tone(
        0.8
    )

    gap = np.zeros(
        16_000,
        dtype=np.float32,
    )

    waveform = np.concatenate(
        [
            tone,
            gap,
            tone,
        ]
    )

    audio_path = create_standard_wav(
        tmp_path / "segments.wav",
        waveform,
    )

    result = service.analyze(
        audio_path
    )

    assert len(result.segments) == 2
    assert (
        result.segments[0].segment_id
        == "SEG-0001"
    )
    assert (
        result.segments[1].segment_id
        == "SEG-0002"
    )
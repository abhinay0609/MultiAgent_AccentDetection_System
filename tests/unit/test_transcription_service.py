"""Unit tests for TranscriptionService."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from src.services.transcription_service import (
    InvalidTranscriptionInputError,
    TranscriptionService,
    TranscriptionServiceConfiguration,
)


class FakeWhisperModel:
    """Small fake matching faster-whisper's transcribe interface."""

    def __init__(
        self,
        segments,
        info,
    ) -> None:
        self.segments = segments
        self.info = info
        self.calls = []

    def transcribe(
        self,
        audio_path,
        **kwargs,
    ):
        self.calls.append(
            {
                "audio_path": audio_path,
                "kwargs": kwargs,
            }
        )

        return iter(
            self.segments
        ), self.info


def create_audio_file(
    tmp_path: Path,
) -> Path:
    audio_path = (
        tmp_path
        / "standardized.wav"
    )

    audio_path.write_bytes(
        b"fake wav bytes"
    )

    return audio_path


def create_info(
    *,
    language: str = "en",
    probability: float = 0.98,
    duration: float = 10.0,
):
    return SimpleNamespace(
        language=language,
        language_probability=probability,
        duration=duration,
    )


def create_segment(
    *,
    segment_id: int = 0,
    start: float = 0.0,
    end: float = 4.0,
    text: str = "This is a test.",
    avg_logprob: float = -0.2,
    no_speech_prob: float = 0.01,
    compression_ratio: float = 1.2,
    temperature: float = 0.0,
):
    return SimpleNamespace(
        id=segment_id,
        start=start,
        end=end,
        text=text,
        avg_logprob=avg_logprob,
        no_speech_prob=no_speech_prob,
        compression_ratio=compression_ratio,
        temperature=temperature,
    )


def test_transcribes_valid_english_audio(
    tmp_path: Path,
) -> None:
    fake_model = FakeWhisperModel(
        segments=[
            create_segment(
                segment_id=0,
                start=0.0,
                end=4.0,
                text="The stale smell of old beer lingers.",
            ),
            create_segment(
                segment_id=1,
                start=4.0,
                end=8.0,
                text="It takes heat to bring out the odor.",
            ),
        ],
        info=create_info(
            duration=8.0
        ),
    )

    service = TranscriptionService(
        model=fake_model
    )

    result = service.transcribe(
        create_audio_file(
            tmp_path
        )
    )

    assert (
        result.language.detected_language
        == "en"
    )
    assert (
        result.language
        .is_expected_language
    )
    assert len(result.segments) == 2
    assert (
        result.segments[0]
        .segment_id
        == "TRANS-0001"
    )
    assert (
        result.segments[1]
        .segment_id
        == "TRANS-0002"
    )
    assert "stale smell" in (
        result.raw_transcript
    )
    assert result.quality.empty_transcript is False
    assert (
        result.quality.total_word_count
        > 0
    )


def test_no_speech_probability_is_preserved(
    tmp_path: Path,
) -> None:
    fake_model = FakeWhisperModel(
        segments=[
            create_segment(
                no_speech_prob=0.25
            )
        ],
        info=create_info(
            duration=4.0
        ),
    )

    result = TranscriptionService(
        model=fake_model
    ).transcribe(
        create_audio_file(
            tmp_path
        )
    )

    assert (
        result.segments[0]
        .no_speech_probability
        == pytest.approx(
            0.25
        )
    )


def test_low_log_probability_flags_segment(
    tmp_path: Path,
) -> None:
    fake_model = FakeWhisperModel(
        segments=[
            create_segment(
                avg_logprob=-1.5
            )
        ],
        info=create_info(
            duration=4.0
        ),
    )

    result = TranscriptionService(
        model=fake_model
    ).transcribe(
        create_audio_file(
            tmp_path
        )
    )

    assert (
        result.segments[0]
        .low_confidence
    )

    # Low log probability alone does not exclude it.
    assert (
        result.segments[0]
        .usable
    )


def test_high_no_speech_probability_excludes_segment(
    tmp_path: Path,
) -> None:
    fake_model = FakeWhisperModel(
        segments=[
            create_segment(
                no_speech_prob=0.90
            )
        ],
        info=create_info(
            duration=4.0
        ),
    )

    result = TranscriptionService(
        model=fake_model
    ).transcribe(
        create_audio_file(
            tmp_path
        )
    )

    assert (
        result.segments[0]
        .low_confidence
    )
    assert not result.segments[0].usable
    assert (
        "high_no_speech_probability"
        in result.segments[0]
        .exclusion_reason
    )
    assert result.display_transcript == ""
    assert result.quality.empty_transcript


def test_high_compression_ratio_excludes_segment(
    tmp_path: Path,
) -> None:
    fake_model = FakeWhisperModel(
        segments=[
            create_segment(
                compression_ratio=3.0
            )
        ],
        info=create_info(
            duration=4.0
        ),
    )

    result = TranscriptionService(
        model=fake_model
    ).transcribe(
        create_audio_file(
            tmp_path
        )
    )

    assert not result.segments[0].usable
    assert (
        "high_compression_ratio"
        in result.segments[0]
        .exclusion_reason
    )


def test_detects_non_english_language(
    tmp_path: Path,
) -> None:
    fake_model = FakeWhisperModel(
        segments=[
            create_segment()
        ],
        info=create_info(
            language="es",
            probability=0.95,
            duration=4.0,
        ),
    )

    result = TranscriptionService(
        model=fake_model
    ).transcribe(
        create_audio_file(
            tmp_path
        )
    )

    assert (
        result.language.detected_language
        == "es"
    )
    assert not (
        result.language
        .is_expected_language
    )


def test_empty_segments_produce_empty_transcript(
    tmp_path: Path,
) -> None:
    fake_model = FakeWhisperModel(
        segments=[],
        info=create_info(
            duration=5.0
        ),
    )

    result = TranscriptionService(
        model=fake_model
    ).transcribe(
        create_audio_file(
            tmp_path
        )
    )

    assert result.segments == []
    assert result.raw_transcript == ""
    assert result.display_transcript == ""
    assert result.quality.empty_transcript
    assert (
        result.quality.quality_label
        == "poor"
    )


def test_non_wav_input_is_rejected(
    tmp_path: Path,
) -> None:
    input_path = (
        tmp_path
        / "audio.mp3"
    )

    input_path.write_bytes(
        b"fake audio"
    )

    service = TranscriptionService(
        model=FakeWhisperModel(
            segments=[],
            info=create_info(),
        )
    )

    with pytest.raises(
        InvalidTranscriptionInputError
    ):
        service.transcribe(
            input_path
        )


def test_missing_input_is_rejected(
    tmp_path: Path,
) -> None:
    service = TranscriptionService(
        model=FakeWhisperModel(
            segments=[],
            info=create_info(),
        )
    )

    with pytest.raises(
        FileNotFoundError
    ):
        service.transcribe(
            tmp_path
            / "missing.wav"
        )


def test_model_receives_expected_configuration(
    tmp_path: Path,
) -> None:
    fake_model = FakeWhisperModel(
        segments=[
            create_segment()
        ],
        info=create_info(),
    )

    configuration = TranscriptionServiceConfiguration(
        model_name="small.en",
        device="cpu",
        compute_type="int8",
        beam_size=5,
        vad_filter=False,
    )

    service = TranscriptionService(
        configuration=configuration,
        model=fake_model,
    )

    service.transcribe(
        create_audio_file(
            tmp_path
        )
    )

    call = fake_model.calls[0]

    assert (
        call["kwargs"]["language"]
        == "en"
    )
    assert (
        call["kwargs"]["beam_size"]
        == 5
    )
    assert (
        call["kwargs"]["vad_filter"]
        is False
    )
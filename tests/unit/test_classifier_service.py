"""Unit tests for the Accent Classifier service."""

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch

from src.schemas.classification import SUPPORTED_ACCENT_LABELS
from src.schemas.media import SpeechSegment
from src.services.classifier_service import (
    AccentClassifierService,
    ClassifierInputError,
)


class FakeModel:
    def __init__(self) -> None:
        self.chunk_sizes: list[int] = []

    def classify_batch(
        self,
        audio: torch.Tensor,
    ) -> tuple[torch.Tensor, None, None, None]:
        self.chunk_sizes.append(audio.shape[1])
        scores = torch.zeros(
            (1, len(SUPPORTED_ACCENT_LABELS)),
            dtype=torch.float32,
        )
        scores[0, 0] = 0.8
        return scores, None, None, None


def test_classifier_uses_usable_16khz_mono_speech_chunks(
    monkeypatch,
    tmp_path: Path,
) -> None:
    audio_path = tmp_path / "standardized.wav"
    sf.write(
        audio_path,
        np.zeros(12 * 16_000, dtype=np.float32),
        16_000,
    )
    model = FakeModel()
    service = AccentClassifierService()
    monkeypatch.setattr(
        service,
        "_load_model",
        lambda: (model, SUPPORTED_ACCENT_LABELS),
    )
    segments = [
        SpeechSegment(
            segment_id="SEG-0001",
            start_seconds=1.0,
            end_seconds=11.0,
            duration_seconds=10.0,
            usable=True,
        ),
        SpeechSegment(
            segment_id="SEG-0002",
            start_seconds=0.0,
            end_seconds=5.0,
            duration_seconds=5.0,
            usable=False,
            exclusion_reason="not speech",
        ),
    ]

    result = service.classify(audio_path, segments)

    assert result.labels == SUPPORTED_ACCENT_LABELS
    assert len(result.chunks) == 2
    assert model.chunk_sizes == [5 * 16_000, 5 * 16_000]
    assert result.chunks[0].start_seconds == 1.0
    assert result.chunks[-1].end_seconds == 11.0
    assert result.chunks[0].scores[0] == pytest.approx(0.8)


def test_classifier_rejects_nonstandard_sample_rate(
    tmp_path: Path,
) -> None:
    audio_path = tmp_path / "wrong-rate.wav"
    sf.write(
        audio_path,
        np.zeros(2 * 8_000, dtype=np.float32),
        8_000,
    )
    service = AccentClassifierService()

    with pytest.raises(
        ClassifierInputError,
        match="16 kHz",
    ):
        service.classify(
            audio_path,
            [
                SpeechSegment(
                    segment_id="SEG-0001",
                    start_seconds=0.0,
                    end_seconds=2.0,
                    duration_seconds=2.0,
                )
            ],
        )

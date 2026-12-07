"""Inference service for the local CommonAccent ECAPA classifier."""

from __future__ import annotations

import json
import math
import re
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import soundfile as sf

from src.schemas.classification import (
    ACCENT_MODEL_NAME,
    SUPPORTED_ACCENT_LABELS,
)
from src.schemas.media import SpeechSegment

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_DIRECTORY = PROJECT_ROOT / "accent_ecapa_model"
MODEL_SAMPLE_RATE_HZ = 16_000
MODEL_CHUNK_SECONDS = 5.0
MINIMUM_CHUNK_SECONDS = 1.0


class ClassifierServiceError(RuntimeError):
    """Raised when accent model inference cannot complete."""


class ClassifierModelLoadError(ClassifierServiceError):
    """Raised when the local accent model cannot be loaded."""


class ClassifierInputError(ClassifierServiceError):
    """Raised when standardized audio is invalid for this model."""


class NoUsableSpeechSegmentsError(ClassifierInputError):
    """Raised when no usable speech chunks are available."""


class ClassifierInferenceError(ClassifierServiceError):
    """Raised when the accent model returns invalid scores."""


@dataclass(frozen=True, slots=True)
class ChunkModelScores:
    """Raw model scores for one classified speech chunk."""

    start_seconds: float
    end_seconds: float
    scores: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class ClassifierScores:
    """Raw model scores and label order for an audio input."""

    labels: tuple[str, ...]
    chunks: tuple[ChunkModelScores, ...]
    model_name: str = ACCENT_MODEL_NAME


class AccentClassifierService:
    """Run the local ECAPA model on usable speech intervals."""

    def __init__(
        self,
        model_directory: str | Path = DEFAULT_MODEL_DIRECTORY,
        *,
        device: str = "cpu",
    ) -> None:
        self.model_directory = Path(model_directory).resolve()
        self.device = device
        self._model: Any | None = None
        self._labels: tuple[str, ...] = ()

    def classify(
        self,
        audio_path: str | Path,
        speech_segments: Sequence[SpeechSegment],
    ) -> ClassifierScores:
        """Return raw cosine-similarity scores for usable speech chunks."""

        resolved_audio_path = Path(audio_path)
        if not resolved_audio_path.is_file():
            raise ClassifierInputError(
                "Standardized audio file does not exist."
            )

        try:
            waveform, sample_rate = sf.read(
                resolved_audio_path,
                dtype="float32",
                always_2d=False,
            )
        except (OSError, RuntimeError, ValueError) as error:
            raise ClassifierInputError(
                "Unable to read standardized audio."
            ) from error

        if sample_rate != MODEL_SAMPLE_RATE_HZ:
            raise ClassifierInputError(
                "Accent model requires 16 kHz standardized audio."
            )
        if getattr(waveform, "ndim", 0) != 1:
            raise ClassifierInputError(
                "Accent model requires mono standardized audio."
            )
        if len(waveform) == 0:
            raise ClassifierInputError(
                "Standardized audio is empty."
            )

        chunks = self._extract_chunks(
            waveform=waveform,
            speech_segments=speech_segments,
        )
        model, labels = self._get_model()

        try:
            import torch
        except ImportError as error:
            raise ClassifierModelLoadError(
                "PyTorch is required for accent classification."
            ) from error

        predictions: list[ChunkModelScores] = []
        for start_sample, end_sample in chunks:
            audio_chunk = torch.from_numpy(
                waveform[start_sample:end_sample].copy()
            ).unsqueeze(0).to(self.device)
            try:
                with torch.inference_mode():
                    model_output = model.classify_batch(audio_chunk)
                raw_scores = model_output[0]
            except (RuntimeError, ValueError, TypeError, IndexError) as error:
                raise ClassifierInferenceError(
                    "The ECAPA model failed to classify a speech chunk."
                ) from error

            if (
                raw_scores.ndim != 2
                or raw_scores.shape[0] != 1
                or raw_scores.shape[1] != len(labels)
            ):
                raise ClassifierInferenceError(
                    "The ECAPA model returned a score shape that does not "
                    "match its label encoder."
                )

            score_values = tuple(
                float(value)
                for value in raw_scores[0].detach().cpu().tolist()
            )
            if not all(math.isfinite(value) for value in score_values):
                raise ClassifierInferenceError(
                    "The ECAPA model returned non-finite scores."
                )

            predictions.append(
                ChunkModelScores(
                    start_seconds=(
                        start_sample / MODEL_SAMPLE_RATE_HZ
                    ),
                    end_seconds=(
                        end_sample / MODEL_SAMPLE_RATE_HZ
                    ),
                    scores=score_values,
                )
            )

        return ClassifierScores(
            labels=labels,
            chunks=tuple(predictions),
        )

    @staticmethod
    def _extract_chunks(
        *,
        waveform: Any,
        speech_segments: Sequence[SpeechSegment],
    ) -> list[tuple[int, int]]:
        chunk_size = int(
            MODEL_CHUNK_SECONDS * MODEL_SAMPLE_RATE_HZ
        )
        minimum_chunk_size = int(
            MINIMUM_CHUNK_SECONDS * MODEL_SAMPLE_RATE_HZ
        )
        audio_size = len(waveform)
        chunks: list[tuple[int, int]] = []

        usable_segments = sorted(
            (
                segment
                for segment in speech_segments
                if segment.usable
            ),
            key=lambda segment: segment.start_seconds,
        )

        for segment in usable_segments:
            start_sample = max(
                0,
                int(segment.start_seconds * MODEL_SAMPLE_RATE_HZ),
            )
            end_sample = min(
                audio_size,
                math.ceil(
                    segment.end_seconds * MODEL_SAMPLE_RATE_HZ
                ),
            )
            if end_sample - start_sample < minimum_chunk_size:
                continue

            cursor = start_sample
            while end_sample - cursor > chunk_size:
                chunk_end = cursor + chunk_size
                remainder = end_sample - chunk_end
                if 0 < remainder < minimum_chunk_size:
                    chunk_end = end_sample
                chunks.append((cursor, chunk_end))
                cursor = chunk_end

            if end_sample - cursor >= minimum_chunk_size:
                chunks.append((cursor, end_sample))

        if not chunks:
            raise NoUsableSpeechSegmentsError(
                "No usable speech segments are long enough to classify."
            )

        return chunks

    def _get_model(self) -> tuple[Any, tuple[str, ...]]:
        if self._model is None:
            self._model, self._labels = self._load_model()
        return self._model, self._labels

    def _load_model(self) -> tuple[Any, tuple[str, ...]]:
        required_files = (
            "hyperparams.yaml",
            "embedding_model.ckpt",
            "classifier.ckpt",
            "label_encoder.ckpt",
        )
        missing_files = [
            filename
            for filename in required_files
            if not (self.model_directory / filename).is_file()
        ]
        if missing_files:
            raise ClassifierModelLoadError(
                "Accent model files are missing: "
                + ", ".join(missing_files)
            )

        try:
            from speechbrain.inference.classifiers import (
                EncoderClassifier,
            )
        except ImportError as error:
            raise ClassifierModelLoadError(
                "SpeechBrain is required for accent classification."
            ) from error

        try:
            hparams_text = (
                self.model_directory
                / "hyperparams.yaml"
            ).read_text(encoding="utf-8")
        except OSError as error:
            raise ClassifierModelLoadError(
                "Unable to read the ECAPA hyperparameters."
            ) from error

        local_path = json.dumps(
            self.model_directory.as_posix()
        )
        hparams_text, replacements = re.subn(
            r"(?m)^pretrained_path:.*$",
            f"pretrained_path: {local_path}",
            hparams_text,
            count=1,
        )
        if replacements != 1 or "accent_encoder.txt" not in hparams_text:
            raise ClassifierModelLoadError(
                "ECAPA hyperparameters do not match the local model files."
            )
        hparams_text = hparams_text.replace(
            "accent_encoder.txt",
            "label_encoder.ckpt",
        )

        try:
            with tempfile.TemporaryDirectory(
                prefix="accent-ecapa-hparams-"
            ) as temporary_directory:
                temporary_hparams = (
                    Path(temporary_directory)
                    / "hyperparams.yaml"
                )
                temporary_hparams.write_text(
                    hparams_text,
                    encoding="utf-8",
                )
                model = EncoderClassifier.from_hparams(
                    source=temporary_directory,
                    hparams_file="hyperparams.yaml",
                    savedir=None,
                    run_opts={"device": self.device},
                )
        except (
            OSError,
            RuntimeError,
            ValueError,
            KeyError,
            TypeError,
            AttributeError,
        ) as error:
            raise ClassifierModelLoadError(
                "Unable to load the local CommonAccent ECAPA model."
            ) from error

        try:
            index_to_label = model.hparams.label_encoder.ind2lab
            labels = tuple(
                index_to_label[index]
                for index in range(len(index_to_label))
            )
            model.hparams.label_encoder.expect_len(len(labels))
        except (AttributeError, KeyError, TypeError, ValueError) as error:
            raise ClassifierModelLoadError(
                "The ECAPA label encoder is invalid."
            ) from error

        if (
            len(labels) != len(SUPPORTED_ACCENT_LABELS)
            or set(labels) != set(SUPPORTED_ACCENT_LABELS)
        ):
            raise ClassifierModelLoadError(
                "ECAPA labels do not match the supported accent taxonomy."
            )

        model.eval()
        return model, labels
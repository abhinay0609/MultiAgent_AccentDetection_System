"""Run one manual transcription using faster-whisper small."""

from pathlib import Path

from faster_whisper import WhisperModel

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_DIRECTORY = (
    PROJECT_ROOT
    / "models"
    / "faster-whisper-small"
)

AUDIO_PATH = (
    PROJECT_ROOT
    / "data"
    / "test_samples"
    / "harvard.wav"
)


def main() -> None:
    if not AUDIO_PATH.exists():
        raise FileNotFoundError(
            f"Test audio was not found: {AUDIO_PATH}"
        )

    model = WhisperModel(
        str(MODEL_DIRECTORY),
        device="cpu",
        compute_type="int8",
    )

    segments, info = model.transcribe(
        str(AUDIO_PATH),
        language="en",
        beam_size=5,
        vad_filter=False,
    )

    print("=" * 72)
    print("TRANSCRIPTION RESULT")
    print("=" * 72)

    print(
        f"Detected language: {info.language}"
    )
    print(
        f"Language probability: "
        f"{info.language_probability:.4f}"
    )
    print(
        f"Audio duration: "
        f"{info.duration:.2f} seconds"
    )
    print()

    full_text_parts = []

    for segment in segments:
        text = segment.text.strip()

        if text:
            full_text_parts.append(text)

        print(
            f"[{segment.start:.2f}s "
            f"-> {segment.end:.2f}s] "
            f"{text}"
        )

    print()
    print("Full transcript:")
    print(" ".join(full_text_parts))


if __name__ == "__main__":
    main()
"""Download and verify the faster-whisper small.en model.

The model is downloaded from Hugging Face through faster-whisper.

Run from the project root:

    python src/experiments/download_whisper_model.py
"""

from pathlib import Path

from faster_whisper import WhisperModel

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_DIRECTORY = (
    PROJECT_ROOT
    / "models"
    / "faster-whisper-small.en"
)

MODEL_NAME = "small.en"

DEVICE = "cpu"

COMPUTE_TYPE = "int8"


def main() -> None:
    print("=" * 72)
    print("FASTER-WHISPER MODEL DOWNLOAD")
    print("=" * 72)

    MODEL_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    print(f"Model name: {MODEL_NAME}")
    print(f"Device: {DEVICE}")
    print(f"Compute type: {COMPUTE_TYPE}")
    print(f"Download directory: {MODEL_DIRECTORY}")
    print()
    print(
        "Downloading the model if it is not already present..."
    )

    model = WhisperModel(
        MODEL_NAME,
        device=DEVICE,
        compute_type=COMPUTE_TYPE,
        download_root=str(
            MODEL_DIRECTORY
        ),
    )

    print()
    print("Model loaded successfully.")
    print(
        "The model is ready for CPU int8 transcription."
    )

    del model


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print()
        print("=" * 72)
        print("MODEL DOWNLOAD FAILED")
        print("=" * 72)
        print(
            f"{type(error).__name__}: {error}"
        )
        raise
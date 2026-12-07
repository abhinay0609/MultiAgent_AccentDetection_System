"""Tests for Streamlit input routing."""

from uuid import uuid4

from app.ui import streamlit_app
from src.config.constants import InputSourceType
from src.config.settings import Settings


class CapturingWorkflow:
    def __init__(self) -> None:
        self.initial_state = None

    def stream(self, initial_state, *, stream_mode: str):
        assert stream_mode == "updates"
        self.initial_state = initial_state
        return iter(())


class ProgressCapture:
    def write(self, _message: str) -> None:
        pass

    def caption(self, _message: str) -> None:
        pass


def test_public_url_is_passed_to_workflow(monkeypatch, tmp_path) -> None:
    settings = Settings(
        _env_file=None,
        logs_directory=tmp_path / "logs",
        enable_gemini_linguistic_analysis=False,
    )
    workflow = CapturingWorkflow()
    monkeypatch.setattr(streamlit_app, "get_settings", lambda: settings)
    monkeypatch.setattr(
        streamlit_app,
        "initialize_logging",
        lambda *_args: str(tmp_path / "application.log"),
    )
    monkeypatch.setattr(
        streamlit_app,
        "build_workflow",
        lambda *, settings: workflow,
    )

    result = streamlit_app._process_input(
        job_id=uuid4(),
        enable_gemini=False,
        progress=ProgressCapture(),
        public_url="https://youtu.be/ZU0f8_C5Pm0",
    )

    assert workflow.initial_state is not None
    assert workflow.initial_state.media_request.source_type == (
        InputSourceType.PUBLIC_URL
    )
    assert str(workflow.initial_state.media_request.public_url) == (
        "https://youtu.be/ZU0f8_C5Pm0"
    )
    assert result.job.source_type == InputSourceType.PUBLIC_URL
    assert result.input_type == InputSourceType.PUBLIC_URL.value

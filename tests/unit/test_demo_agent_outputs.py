"""Tests for demo CLI input validation."""

import sys

import pytest

import demo_agent_outputs


def test_demo_rejects_example_youtube_url_before_running(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "demo_agent_outputs.py",
            "--url",
            "https://youtu.be/REAL_VIDEO_ID",
        ],
    )

    with pytest.raises(SystemExit) as error:
        demo_agent_outputs.main()

    assert error.value.code == 2
    assert "--url contains an example placeholder" in capsys.readouterr().err

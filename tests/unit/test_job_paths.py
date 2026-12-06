from uuid import uuid4

import pytest

from src.utils.job_paths import JobPathManager


def test_job_directories_are_created(
    tmp_path,
) -> None:
    manager = JobPathManager(
        tmp_path / "jobs"
    )

    job_id = uuid4()

    paths = manager.create_job_paths(
        job_id
    )

    assert paths.root.is_dir()
    assert paths.input.is_dir()
    assert paths.download.is_dir()
    assert paths.working.is_dir()
    assert paths.chunks.is_dir()
    assert paths.output.is_dir()
    assert paths.report.is_dir()
    assert paths.logs.is_dir()

    assert paths.root.name == str(job_id)


def test_invalid_job_id_is_rejected(
    tmp_path,
) -> None:
    manager = JobPathManager(
        tmp_path / "jobs"
    )

    with pytest.raises(
        ValueError
    ):
        manager.create_job_paths(
            "../../unsafe"
        )


def test_job_directory_can_be_deleted(
    tmp_path,
) -> None:
    manager = JobPathManager(
        tmp_path / "jobs"
    )

    job_id = uuid4()
    paths = manager.create_job_paths(
        job_id
    )

    assert paths.root.exists()

    deleted = manager.delete_job(
        job_id
    )

    assert deleted is True
    assert not paths.root.exists()


def test_deleting_missing_job_returns_false(
    tmp_path,
) -> None:
    manager = JobPathManager(
        tmp_path / "jobs"
    )

    assert (
        manager.delete_job(
            uuid4()
        )
        is False
    )
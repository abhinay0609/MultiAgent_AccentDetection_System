"""Safe per-job runtime path management."""

import shutil
from dataclasses import dataclass
from pathlib import Path
from uuid import UUID

from src.utils.files import ensure_directory


@dataclass(frozen=True, slots=True)
class JobPaths:
    """Directory locations allocated to one workflow job."""

    root: Path
    input: Path
    download: Path
    working: Path
    chunks: Path
    output: Path
    report: Path
    logs: Path


class JobPathManager:
    """Create and remove isolated job directories."""

    def __init__(
        self,
        jobs_directory: str | Path,
    ) -> None:
        self.jobs_directory = ensure_directory(
            jobs_directory
        )

    @staticmethod
    def normalize_job_id(
        job_id: UUID | str,
    ) -> str:
        """Validate and normalize a UUID job identifier."""

        try:
            return str(
                UUID(str(job_id))
            )
        except (
            ValueError,
            TypeError,
            AttributeError,
        ) as error:
            raise ValueError(
                "job_id must be a valid UUID."
            ) from error

    def get_job_root(
        self,
        job_id: UUID | str,
    ) -> Path:
        """Return the validated root path for one job."""

        safe_job_id = self.normalize_job_id(
            job_id
        )

        root = (
            self.jobs_directory
            / safe_job_id
        ).resolve()

        try:
            root.relative_to(
                self.jobs_directory
            )
        except ValueError as error:
            raise ValueError(
                "Resolved job path is outside "
                "the jobs directory."
            ) from error

        return root

    def create_job_paths(
        self,
        job_id: UUID | str,
    ) -> JobPaths:
        """Create and return all directories required by one job."""

        root = self.get_job_root(
            job_id
        )

        directories = {
            "root": root,
            "input": root / "input",
            "download": root / "input" / "download",
            "working": root / "working",
            "chunks": root / "working" / "chunks",
            "output": root / "output",
            "report": root / "output" / "report",
            "logs": root / "logs",
        }

        for path in directories.values():
            path.mkdir(
                parents=True,
                exist_ok=True,
            )

        return JobPaths(
            **directories
        )

    def delete_job(
        self,
        job_id: UUID | str,
    ) -> bool:
        """Delete a job directory and return whether it existed."""

        root = self.get_job_root(
            job_id
        )

        if not root.exists():
            return False

        shutil.rmtree(root)

        return True
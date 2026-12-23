from pathlib import Path

from pydantic import BaseModel
from syft_job.config import JobSelection

# The folder that holds worker records. It is a sibling of the SyftBox folder,
# not inside it, so a worker's heartbeat, rewritten every few seconds, never
# becomes a sync event.
WORKERS_DIR_NAME = ".syft-workers"


class WorkersConfig(BaseModel):
    """Settings for running jobs in worker processes."""

    syftbox_folder: Path
    job_selection: JobSelection = "claim"

    @property
    def workers_dir(self) -> Path:
        """Where worker records live: a sibling of the SyftBox folder."""
        return self.syftbox_folder.parent / WORKERS_DIR_NAME

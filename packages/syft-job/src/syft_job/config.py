import os
import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from .migrations.registry import JOB_PROTOCOL_VERSION

# Job dirs under inbox/<ds_email>/ and review/<ds_email>/ live inside a
# protocol-version segment ("v0", "v1", ...).
PROTOCOL_DIR_RE = re.compile(r"^v\d+$")

# "true" lets a job keep the permission files that it writes into outputs/.
ALLOW_OUTPUT_PERMISSION_FILES_ENV = "SYFT_JOB_ALLOW_OUTPUT_PERMISSION_FILES"

# Where the main node runs approved jobs: "inline" in its own process, or
# "workers" handed off to syft-workers worker processes.
EXECUTION_MODE_ENV = "SYFT_JOB_EXECUTION_MODE"
ExecutionMode = Literal["inline", "workers"]


def execution_mode_from_env() -> ExecutionMode:
    """Read EXECUTION_MODE_ENV. Unset means "inline".

    Raises:
        ValueError: If the value is not "inline" or "workers".
    """
    value = os.environ.get(EXECUTION_MODE_ENV)
    if value is None:
        return "inline"
    if value.lower() not in ("inline", "workers"):
        raise ValueError(
            f"{EXECUTION_MODE_ENV} must be 'inline' or 'workers', got {value!r}"
        )
    return value.lower()  # type: ignore[return-value]


# Which approved jobs a worker runs when execution_mode is "workers": "claim"
# (workers race to claim any unassigned approved job), or "assign" (the main
# node's dispatcher assigns each job to a worker).
JOB_SELECTION_ENV = "SYFT_JOB_SELECTION"
JobSelection = Literal["claim", "assign"]


def job_selection_from_env() -> JobSelection:
    """Read JOB_SELECTION_ENV. Unset means "claim".

    Raises:
        ValueError: If the value is not "claim" or "assign".
    """
    value = os.environ.get(JOB_SELECTION_ENV)
    if value is None:
        return "claim"
    if value.lower() not in ("claim", "assign"):
        raise ValueError(
            f"{JOB_SELECTION_ENV} must be 'claim' or 'assign', got {value!r}"
        )
    return value.lower()  # type: ignore[return-value]


def output_permission_files_allowed() -> bool:
    """Read ALLOW_OUTPUT_PERMISSION_FILES_ENV. Unset means False.

    Raises:
        ValueError: If the value is not "true" or "false".
    """
    value = os.environ.get(ALLOW_OUTPUT_PERMISSION_FILES_ENV)
    if value is None:
        return False
    if value.lower() not in ("true", "false"):
        raise ValueError(
            f"{ALLOW_OUTPUT_PERMISSION_FILES_ENV} must be 'true' or 'false', "
            f"got {value!r}"
        )
    return value.lower() == "true"


def is_protocol_dir_name(name: str) -> bool:
    return PROTOCOL_DIR_RE.match(name) is not None


def protocol_dir_name(protocol_version: str) -> str:
    """The path segment for a protocol version."""
    return f"v{protocol_version}"


class SyftJobConfig(BaseModel):
    """Configuration for SyftJob system."""

    syftbox_folder: Path = Field(..., description="Path to SyftBox root folder")
    current_user_email: str = Field(..., description="User email address")
    has_do_role: bool = Field(
        default=False, description="Whether the owning manager has the DO role"
    )
    allow_output_permission_files: bool = Field(
        default_factory=output_permission_files_allowed,
        description="Whether a job keeps the permission files it writes into outputs/",
    )
    execution_mode: ExecutionMode = Field(
        default_factory=execution_mode_from_env,
        description=(
            "Where the main node runs approved jobs: 'inline' (default) in its "
            "own process, or 'workers' handed off to syft-workers processes"
        ),
    )
    job_selection: JobSelection = Field(
        default_factory=job_selection_from_env,
        description=(
            "When execution_mode is 'workers', how workers get jobs: 'claim' "
            "(default, workers race to claim) or 'assign' (the dispatcher "
            "assigns each job to a worker)"
        ),
    )

    @property
    def syftbox_folder_path_str(self) -> str:
        return str(self.syftbox_folder.expanduser().resolve())

    @classmethod
    def from_syftbox_folder(
        cls, syftbox_folder_path: str, email: str
    ) -> "SyftJobConfig":
        """
        Load configuration from SyftBox folder path with explicit email.

        Args:
            syftbox_folder_path: Path to the SyftBox folder
            email: User email address (explicit, no inference from folder name)

        Returns:
            SyftJobConfig instance
        """
        syftbox_path = Path(syftbox_folder_path).expanduser().resolve()

        if not syftbox_path.exists():
            raise FileNotFoundError(f"SyftBox folder not found: {syftbox_folder_path}")

        if not syftbox_path.is_dir():
            raise ValueError(f"Path is not a directory: {syftbox_folder_path}")

        return cls(syftbox_folder=syftbox_path, current_user_email=email)

    def get_user_dir(self, user_email: str) -> Path:
        """
        Get the directory path for a specific user (peer).

        New structure: SyftBox/<user_email>/
        (No datasites folder)
        """
        return self.syftbox_folder / user_email

    def get_job_dir(self, user_email: str) -> Path:
        """
        Get the job directory path for a specific user.

        Path: SyftBox/<user_email>/app_data/job/
        """
        return self.get_user_dir(user_email) / "app_data" / "job"

    def get_all_submissions_dir(self, datasite_email: str) -> Path:
        """
        Get the inbox directory for job submissions.

        Path: SyftBox/<datasite_email>/app_data/job/inbox/
        """
        return self.get_job_dir(datasite_email) / "inbox"

    def get_requests_dir(self, datasite_email: str) -> Path:
        """
        Get the directory for api calls (requests).

        Path: SyftBox/<datasite_email>/app_data/job/requests/

        A request names an api and holds only the files the caller chooses,
        such as code/params.json. The api supplies the code.
        """
        return self.get_job_dir(datasite_email) / "requests"

    def get_review_dir(self, datasite_email: str) -> Path:
        """
        Get the review directory for job state and results.

        Path: SyftBox/<datasite_email>/app_data/job/review/
        """
        return self.get_job_dir(datasite_email) / "review"

    def get_job_submission_dir(
        self,
        datasite_email: str,
        ds_email: str,
        job_name: str,
        protocol_version: str = JOB_PROTOCOL_VERSION,
    ) -> Path:
        """
        Get the inbox path for a specific job.

        Path: SyftBox/<datasite_email>/app_data/job/inbox/<ds_email>/v<n>/<job_name>/
        """
        base = self.get_all_submissions_dir(datasite_email) / ds_email
        return base / protocol_dir_name(protocol_version) / job_name

    def get_request_job_dir(
        self,
        datasite_email: str,
        ds_email: str,
        job_name: str,
        protocol_version: str = JOB_PROTOCOL_VERSION,
    ) -> Path:
        """
        Get the requests path for a specific api call.

        Path: SyftBox/<datasite_email>/app_data/job/requests/<ds_email>/v<n>/<job_name>/
        """
        base = self.get_requests_dir(datasite_email) / ds_email
        return base / protocol_dir_name(protocol_version) / job_name

    def get_review_job_dir(
        self,
        datasite_email: str,
        ds_email: str,
        job_name: str,
        protocol_version: str = JOB_PROTOCOL_VERSION,
    ) -> Path:
        """
        Get the review path for a specific job.

        Path: SyftBox/<datasite_email>/app_data/job/review/<ds_email>/v<n>/<job_name>/
        """
        base = self.get_review_dir(datasite_email) / ds_email
        return base / protocol_dir_name(protocol_version) / job_name

    def _get_job_submission_dir_for_me(
        self,
        target_datasite_owner_email: str,
        protocol_version: str = JOB_PROTOCOL_VERSION,
    ) -> Path:
        """Get my inbox directory on the target datasite owner's job folder."""
        base = (
            self.get_all_submissions_dir(target_datasite_owner_email)
            / self.current_user_email
        )
        return base / protocol_dir_name(protocol_version)

"""A job submission: when all its files arrived, and which exact files were approved.

The submitter can write its inbox folder at any time, and sync delivers a job
in any number of batches. A job counts as received only when its files hash to
the value the submitter declared in config.yaml. The data owner then records
the hash of what it received, later the hash of what it approved, and the
runner executes a fresh copy only after checking it against the approved hash.
The record lives in the owner's review/, where the submitter holds no grant on it.
"""

import hashlib
import os
import shutil
from datetime import datetime
from pathlib import Path
from typing import Literal, Optional
from uuid import uuid4

from pydantic import BaseModel
from syft_permissions import Access, Rule, RuleSet
from syft_permissions.spec.ruleset import PERMISSION_FILE_NAME

# Strict schema: only these entries are allowed in a job submission.
SUBMISSION_ENTRIES = frozenset({"code", "run.sh", "config.yaml"})

# A request (an api call) holds request.yaml plus the files the call sends;
# which files those may be is the api's to say.
REQUEST_FILE_NAME = "request.yaml"

# Files the DO writes into the job a request becomes, so a call can't send them.
RESERVED_CALL_FILES = frozenset({REQUEST_FILE_NAME, "config.yaml"})

# The header of a request's config.yaml that names the api it calls.
API_HEADER = "api"

# The entries the submitter's hash covers. config.yaml carries that hash, so it
# cannot be part of it.
CODE_ENTRIES = frozenset({"code", "run.sh"})

# Names that sync never carries, mirrored from syft.sync.utils.path_filters,
# which syft-job cannot import. A test in tests/unit keeps the two equal.
SYNC_EXCLUDED_NAMES = frozenset(
    {
        ".venv",
        ".git",
        "__pycache__",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        "node_modules",
        ".DS_Store",
    }
)

# config.yaml header where the submitter declares code_hash() of its job.
SUBMISSION_HASH_HEADER = "submission_hash"

# The data owner's record of a job, in review/.
OWNER_RECORD_FILENAME = "owner_record.json"

# The data owner's record of which worker runs a job, in review/ with no grant.
ASSIGNMENT_FILENAME = "assignment.json"

# The worker_id and assigned_by a job gets when the main process runs it
# in-line, with no worker.
INLINE_WORKER_ID = "inline"


class InvalidSubmissionError(ValueError):
    """The submission holds a symlink, or not the expected entries."""


class OwnerJobRecord(BaseModel):
    """The data owner's own record of a job: what it received and approved.

    Only the data owner writes it, so the submitter can't change it.
    """

    received_hash: str
    received_at: datetime
    approved_hash: Optional[str] = None
    approved_by: Optional[str] = None
    approved_at: Optional[datetime] = None
    approval_method: Optional[str] = None
    # Set when the DO turned an api call (a request) into this job. The runner
    # runs the job with that api's policies. Only the DO writes it.
    api_name: Optional[str] = None


class JobAssignment(BaseModel):
    """Names the one worker that runs a job, so no job runs twice.

    Whoever creates the file first owns the job. In this version only the data
    owner writes it, either the main node or an in-line run. It stays in
    review/ with no grant, so the submitter never sees it.
    """

    worker_id: str
    assigned_by: Literal["worker", "main", "inline"]
    assigned_at: datetime
    share_outputs: bool = False
    share_logs: bool = False
    finished_at: Optional[datetime] = None


def _is_skipped(relative: Path) -> bool:
    """Permission files, in any case, and names that sync never carries."""
    if relative.name.casefold() == PERMISSION_FILE_NAME.casefold():
        return True
    return any(part in SYNC_EXCLUDED_NAMES for part in relative.parts)


def _digest(
    submission_dir: Path,
    entries: Optional[frozenset[str]],
    skip: frozenset[str] = frozenset(),
) -> str:
    digest = hashlib.sha256()
    # Sort on the posix string: WindowsPath sorts case-insensitively.
    files = sorted(
        (
            path
            for path in submission_dir.rglob("*")
            if path.is_file()
            and not _is_skipped(relative := path.relative_to(submission_dir))
            and (entries is None or relative.parts[0] in entries)
            and relative.as_posix() not in skip
        ),
        key=lambda path: path.relative_to(submission_dir).as_posix(),
    )
    for path in files:
        digest.update(path.relative_to(submission_dir).as_posix().encode())
        digest.update(b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def code_hash(submission_dir: Path) -> str:
    """SHA-256 over run.sh and code/: the hash the submitter declares."""
    return _digest(submission_dir, CODE_ENTRIES)


def request_hash(request_dir: Path) -> str:
    """SHA-256 over every file of a request but request.yaml, which carries it."""
    return _digest(request_dir, None, skip=frozenset({REQUEST_FILE_NAME}))


def submission_hash(submission_dir: Path) -> str:
    """SHA-256 over every file of a submission: code/, run.sh and config.yaml.

    config.yaml carries the job name, the submission time and the datasets, so
    one digest pins the job, its code and its dataset set. Permission files and
    names that sync never carries are left out.
    """
    return _digest(submission_dir, None)


def validate_submission(submission_dir: Path) -> tuple[bool, str]:
    """Check the strict schema: only code/ + run.sh + config.yaml, and no symlinks.

    A symlink could point at any file on the data owner's machine.

    Returns:
        Tuple of (is_valid, reason_if_invalid)
    """
    entries = {
        e.name for e in submission_dir.iterdir() if e.name != PERMISSION_FILE_NAME
    }
    if entries != SUBMISSION_ENTRIES:
        return False, f"Expected {set(SUBMISSION_ENTRIES)}, got {entries}"
    if not (submission_dir / "code").is_dir():
        return False, "'code' must be a directory"
    if not (submission_dir / "run.sh").is_file():
        return False, "'run.sh' must be a file"
    if not (submission_dir / "config.yaml").is_file():
        return False, "'config.yaml' must be a file"
    return _no_symlinks(submission_dir)


def validate_request(request_dir: Path) -> tuple[bool, str]:
    """Check a request has request.yaml and no symlinks.

    Which other files it may hold is the api's to say, checked against it.
    """
    if not (request_dir / REQUEST_FILE_NAME).is_file():
        return False, f"'{REQUEST_FILE_NAME}' must be a file"
    return _no_symlinks(request_dir)


def _no_symlinks(folder: Path) -> tuple[bool, str]:
    for path in folder.rglob("*"):
        if path.is_symlink():
            return False, f"'{path.relative_to(folder).as_posix()}' is a symlink"
    return True, ""


def copy_submission(source: Path, target: Path) -> None:
    """Copy a submission file by file, skipping what ``submission_hash`` skips.

    Raises:
        InvalidSubmissionError: a symlink appeared in the source.
    """
    target.mkdir(parents=True, exist_ok=True)
    for path in sorted(source.rglob("*")):
        relative = path.relative_to(source)
        if _is_skipped(relative):
            continue
        if path.is_symlink():
            raise InvalidSubmissionError(f"'{relative.as_posix()}' is a symlink")
        destination = target / relative
        if path.is_dir():
            destination.mkdir(parents=True, exist_ok=True)
        else:
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, destination)


def read_owner_record(path: Path) -> Optional[OwnerJobRecord]:
    """The record at ``path``, or None when absent or unreadable."""
    try:
        return OwnerJobRecord.model_validate_json(path.read_text())
    except (OSError, ValueError):
        return None


def claim_owner_record(path: Path, record: OwnerJobRecord) -> bool:
    """Create the record only if there is none; True when this call created it.

    Two data owner processes can receive the same job at once. Only the one
    that creates the record finishes the receipt.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError:
        return False
    with os.fdopen(fd, "w") as f:
        f.write(record.model_dump_json())
        f.flush()
        os.fsync(f.fileno())
    return True


def write_owner_record(path: Path, record: OwnerJobRecord) -> None:
    """Replace the record in one step, so a reader never sees half of it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        temporary.write_text(record.model_dump_json())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def read_assignment(path: Path) -> Optional[JobAssignment]:
    """The assignment at ``path``, or None when absent or unreadable."""
    try:
        return JobAssignment.model_validate_json(path.read_text())
    except (OSError, ValueError):
        return None


def create_assignment(path: Path, assignment: JobAssignment) -> bool:
    """Create the assignment only if there is none; True when this call created it.

    The create is atomic (O_EXCL), so when two processes go for the same job,
    only the one that creates the file runs it. This needs a folder where only
    one process can create a given file, which holds on a local disk.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError:
        return False
    with os.fdopen(fd, "w") as f:
        f.write(assignment.model_dump_json())
        f.flush()
        os.fsync(f.fileno())
    return True


def write_assignment(path: Path, assignment: JobAssignment) -> None:
    """Replace the assignment in one step, so a reader never sees half of it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        temporary.write_text(assignment.model_dump_json())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def lock_for_submitter(folder: Path, ds_email: str) -> None:
    """Make folder read-only for its submitter.

    The permission file is the nearest one for every file below it, so it
    replaces the submitter's write on the folder above.
    """
    ruleset = RuleSet(rules=[Rule(pattern="**", access=Access(read=[ds_email]))])
    ruleset.save(folder / PERMISSION_FILE_NAME)

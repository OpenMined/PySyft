"""Worker records and the cleanup of workers that stopped responding.

A worker writes its own WorkerRecord into the registry and refreshes its
heartbeat. The main node reads the records to see which workers are alive, and
WorkerRegistry.clean_up_dead_workers() frees or fails the job of a worker whose
heartbeat went stale.
"""

import os
import socket
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional
from uuid import uuid4

from pydantic import BaseModel, Field
from syft_job.job_ref import JobRef
from syft_job.job_storage import JobStateNotFoundError, JobStorage
from syft_job.models import JobStatus

from .config import WorkersConfig

# The main node treats a worker whose record is older than this as stopped.
WORKER_DEAD_AFTER_SECONDS = 60


def _now() -> datetime:
    return datetime.now(timezone.utc)


class WorkerRecord(BaseModel):
    """A worker's own record, at <workers_dir>/<worker_id>.json.

    Only that worker writes it. worker_id is stable and never reused.
    """

    worker_id: str = Field(default_factory=lambda: uuid4().hex)
    name: str
    hostname: str
    pid: int
    started_at: datetime
    heartbeat_at: datetime
    current_job_name: Optional[str] = None

    @classmethod
    def for_this_process(
        cls, name: Optional[str] = None, worker_id: Optional[str] = None
    ) -> "WorkerRecord":
        """A fresh record for the current process; name defaults to <host>-<pid>."""
        hostname = socket.gethostname()
        pid = os.getpid()
        now = _now()
        return cls(
            worker_id=worker_id or uuid4().hex,
            name=name or f"{hostname}-{pid}",
            hostname=hostname,
            pid=pid,
            started_at=now,
            heartbeat_at=now,
        )


class WorkerRegistry:
    """Reads and writes worker records, and cleans up workers that stopped.

    Records live in ``workers_config.workers_dir``. Cleanup uses ``job_storage``
    to free or fail a dead worker's job.
    """

    def __init__(self, workers_config: WorkersConfig, job_storage: JobStorage) -> None:
        self.workers_config = workers_config
        self.job_storage = job_storage

    def _record_path(self, worker_id: str) -> Path:
        return self.workers_config.workers_dir / f"{worker_id}.json"

    def write_record(self, record: WorkerRecord) -> None:
        """Write a worker's own record. Only that worker calls this."""
        self.workers_config.workers_dir.mkdir(parents=True, exist_ok=True)
        self._record_path(record.worker_id).write_text(record.model_dump_json())

    def delete_record(self, worker_id: str) -> None:
        self._record_path(worker_id).unlink(missing_ok=True)

    def read_records(self) -> list[WorkerRecord]:
        """Every worker record on disk; an unreadable one is skipped."""
        workers_dir = self.workers_config.workers_dir
        if not workers_dir.exists():
            return []
        records = []
        for path in sorted(workers_dir.glob("*.json")):
            try:
                records.append(WorkerRecord.model_validate_json(path.read_text()))
            except (OSError, ValueError):
                continue
        return records

    def read_live_records(self) -> list[WorkerRecord]:
        return [record for record in self.read_records() if not self._is_dead(record)]

    def read_dead_records(self) -> list[WorkerRecord]:
        return [record for record in self.read_records() if self._is_dead(record)]

    def clean_up_dead_workers(self) -> None:
        """Free or fail the job of every worker whose heartbeat went stale."""
        for record in self.read_dead_records():
            self._clean_up_dead_worker(record)

    def _is_dead(self, record: WorkerRecord) -> bool:
        heartbeat_age_seconds = (_now() - record.heartbeat_at).total_seconds()
        return heartbeat_age_seconds > WORKER_DEAD_AFTER_SECONDS

    def _clean_up_dead_worker(self, record: WorkerRecord) -> None:
        for ref in self._find_refs_assigned_to(record.worker_id):
            self._free_or_fail_job(ref, record)
        self.delete_record(record.worker_id)

    def _find_refs_assigned_to(self, worker_id: str) -> list[JobRef]:
        do_email = self.job_storage.config.current_user_email
        refs = []
        for ref in self.job_storage.iter_review_refs(do_email):
            assignment = self.job_storage.read_assignment(ref)
            if assignment is not None and assignment.worker_id == worker_id:
                refs.append(ref)
        return refs

    def _free_or_fail_job(self, ref: JobRef, record: WorkerRecord) -> None:
        status = self._read_job_status(ref)
        if status == JobStatus.APPROVED:
            # It never started, so another worker can take it.
            self.job_storage.delete_assignment(ref)
        elif status == JobStatus.RUNNING:
            # It may have had side effects, so fail it rather than re-run it.
            reason = f"worker {record.name} stopped responding"
            self.job_storage.mark_failed(ref, reason)

    def _read_job_status(self, ref: JobRef) -> Optional[JobStatus]:
        try:
            return self.job_storage.read_state(ref).status
        except JobStateNotFoundError:
            return None

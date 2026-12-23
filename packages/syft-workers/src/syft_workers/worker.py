"""The worker process: claims approved jobs and runs them off the main loop.

A JobWorker holds its own SyftJobRunner (with no dispatcher, so it runs jobs
itself), a WorkerRegistry, and its WorkerRecord. It does not sync; it reads and
writes the same SyftBox folder as the main node, whose sync sends the results
out. The entry point ``python -m syft_workers.worker`` runs one worker.
"""

import argparse
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from syft_job.config import SyftJobConfig
from syft_job.job_ref import JobRef
from syft_job.job_runner import SyftJobRunner
from syft_job.models import JobStatus
from syft_job.submission import JobAssignment

from .config import WorkersConfig
from .registry import WorkerRecord, WorkerRegistry


def _now() -> datetime:
    return datetime.now(timezone.utc)


class JobWorker:
    """Runs approved jobs in a process of its own, one SyftBox shared with the main node."""

    def __init__(
        self,
        workers_config: WorkersConfig,
        job_config: SyftJobConfig,
        worker_name: Optional[str] = None,
        worker_id: Optional[str] = None,
        max_jobs: Optional[int] = None,
        share_outputs_with_submitter: bool = False,
        share_logs_with_submitter: bool = False,
    ) -> None:
        if workers_config.job_selection != "claim":
            raise NotImplementedError(
                f"job_selection {workers_config.job_selection!r} is not supported yet"
            )
        self.workers_config = workers_config
        self.runner = SyftJobRunner(config=job_config)
        self.registry = WorkerRegistry(workers_config, self.runner.manager)
        self.record = WorkerRecord.for_this_process(
            name=worker_name, worker_id=worker_id
        )
        self.max_jobs = max_jobs
        self.share_outputs_with_submitter = share_outputs_with_submitter
        self.share_logs_with_submitter = share_logs_with_submitter
        self.jobs_run_count = 0
        self.registry.write_record(self.record)

    def claim_and_run_jobs(self) -> None:
        """Claim and run approved jobs up to the job limit, refreshing the heartbeat."""
        self._refresh_heartbeat()
        for ref in self._find_claimable_refs():
            if self._reached_max_jobs():
                return
            if self.runner.manager.claim_assignment(ref, self._new_assignment()):
                self._run_job(ref)

    def run(self) -> None:
        """Poll for jobs, sleeping between passes, until the job limit is hit."""
        while True:
            self.claim_and_run_jobs()
            if self._reached_max_jobs():
                return
            time.sleep(self.runner.poll_interval)

    def _reached_max_jobs(self) -> bool:
        return self.max_jobs is not None and self.jobs_run_count >= self.max_jobs

    def _find_claimable_refs(self) -> list[JobRef]:
        do_email = self.runner.manager.config.current_user_email
        return [
            ref
            for ref in self.runner.manager.iter_review_refs(do_email)
            if self._is_claimable(ref)
        ]

    def _is_claimable(self, ref: JobRef) -> bool:
        approved = self.runner.manager.read_state(ref).status == JobStatus.APPROVED
        unassigned = self.runner.manager.read_assignment(ref) is None
        return approved and unassigned

    def _new_assignment(self) -> JobAssignment:
        return JobAssignment(
            worker_id=self.record.worker_id,
            assigned_by="worker",
            assigned_at=_now(),
            share_outputs_with_submitter=self.share_outputs_with_submitter,
            share_logs_with_submitter=self.share_logs_with_submitter,
        )

    def _run_job(self, ref: JobRef) -> None:
        self.record.current_job_name = ref.job_name
        self._refresh_heartbeat()
        self.runner.run_job(
            ref,
            share_outputs_with_submitter=self.share_outputs_with_submitter,
            share_logs_with_submitter=self.share_logs_with_submitter,
        )
        self._mark_assignment_completed(ref)
        self.jobs_run_count += 1
        self.record.current_job_name = None
        self._refresh_heartbeat()

    def _mark_assignment_completed(self, ref: JobRef) -> None:
        assignment = self.runner.manager.read_assignment(ref)
        if assignment is not None:
            assignment.completed_at = _now()
            self.runner.manager.write_assignment(ref, assignment)

    def _refresh_heartbeat(self) -> None:
        self.record.heartbeat_at = _now()
        self.registry.write_record(self.record)


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m syft_workers.worker")
    parser.add_argument("--syftbox-folder", required=True)
    parser.add_argument("--email", required=True)
    parser.add_argument("--worker-name", default=None)
    parser.add_argument("--worker-id", default=None)
    args = parser.parse_args()

    syftbox_folder = Path(args.syftbox_folder)
    job_config = SyftJobConfig(
        syftbox_folder=syftbox_folder, current_user_email=args.email
    )
    worker = JobWorker(
        WorkersConfig(syftbox_folder=syftbox_folder),
        job_config,
        worker_name=args.worker_name,
        worker_id=args.worker_id,
    )
    worker.run()


if __name__ == "__main__":
    main()

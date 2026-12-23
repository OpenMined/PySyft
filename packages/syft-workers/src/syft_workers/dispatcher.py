from datetime import datetime, timezone
from pathlib import Path

from syft_job.config import JobSelection
from syft_job.job_ref import JobRef
from syft_job.job_storage import JobStorage
from syft_job.submission import JobAssignment

from .config import WorkersConfig
from .registry import WorkerRecord, WorkerRegistry


class JobDispatcher:
    """What the main node hands approved jobs to when workers are on.

    In claim mode the workers pick jobs themselves, so the dispatcher assigns no
    jobs; it only cleans up workers whose heartbeat went stale. In assign mode
    the dispatcher is the one that assigns each approved job to a live worker,
    and the worker runs only the jobs assigned to it. It satisfies the
    Dispatcher protocol that SyftJobRunner expects.
    """

    def __init__(self, registry: WorkerRegistry) -> None:
        self.registry = registry

    @classmethod
    def for_syftbox(
        cls,
        syftbox_folder: Path,
        storage: JobStorage,
        job_selection: JobSelection = "claim",
    ) -> "JobDispatcher":
        """Build a dispatcher for the main node on ``syftbox_folder``.

        Reuses the main node's ``storage`` so job state keeps one source of
        truth, and reads worker records from the ``.syft-workers/`` folder
        beside the SyftBox. ``job_selection`` picks claim or assign mode.
        """
        workers_config = WorkersConfig(
            syftbox_folder=syftbox_folder, job_selection=job_selection
        )
        return cls(WorkerRegistry(workers_config, storage))

    def dispatch(self, approved_jobs: list[JobRef]) -> None:
        # Clean up dead workers first, so a dead worker's freed job can be
        # assigned again in this same pass, and no job goes to a dead worker.
        self.registry.clean_up_dead_workers()
        if self.registry.workers_config.job_selection == "assign":
            self._assign_jobs(approved_jobs)
        # In claim mode the workers claim the jobs themselves, so the dispatcher
        # leaves approved_jobs to them.

    def _assign_jobs(self, approved_jobs: list[JobRef]) -> None:
        """Assign each unassigned approved job to a live worker, round-robin.

        An already assigned job is left alone, so a job a worker is running is
        never reassigned. With no live worker, the jobs stay approved and
        unassigned for a later pass.
        """
        live_workers = self.registry.read_live_records()
        if not live_workers:
            return
        unassigned_jobs = [
            ref
            for ref in approved_jobs
            if self.registry.job_storage.read_assignment(ref) is None
        ]
        for index, ref in enumerate(unassigned_jobs):
            worker = live_workers[index % len(live_workers)]
            self._assign_job_to_worker(ref, worker)

    def _assign_job_to_worker(self, ref: JobRef, worker: WorkerRecord) -> None:
        """Write the one-owner assignment that gives ``ref`` to ``worker``.

        The create is atomic, so when two main-node daemons (approve and
        email_approve) dispatch at once, only one assignment wins and the job
        is never assigned twice.
        """
        assignment = JobAssignment(
            worker_id=worker.worker_id,
            assigned_by="main",
            assigned_at=datetime.now(timezone.utc),
        )
        self.registry.job_storage.claim_assignment(ref, assignment)

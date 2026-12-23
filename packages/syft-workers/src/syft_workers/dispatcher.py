from pathlib import Path

from syft_job.job_ref import JobRef
from syft_job.job_storage import JobStorage

from .config import WorkersConfig
from .registry import WorkerRegistry


class JobDispatcher:
    """What the main node hands approved jobs to when workers are on.

    In claim mode the workers pick jobs themselves, so the dispatcher runs no
    jobs here; it only reaps workers whose heartbeat went stale. It satisfies
    the Dispatcher protocol that SyftJobRunner expects.
    """

    def __init__(self, registry: WorkerRegistry) -> None:
        self.registry = registry

    @classmethod
    def for_syftbox(cls, syftbox_folder: Path, storage: JobStorage) -> "JobDispatcher":
        """Build a claim-mode dispatcher for the main node on ``syftbox_folder``.

        Reuses the main node's ``storage`` so job state keeps one source of
        truth, and reads worker records from the ``.syft-workers/`` folder
        beside the SyftBox.
        """
        registry = WorkerRegistry(WorkersConfig(syftbox_folder=syftbox_folder), storage)
        return cls(registry)

    def dispatch(self, approved_jobs: list[JobRef]) -> None:
        # Claim mode: the workers claim the jobs, so approved_jobs is left to
        # them. The main node's one task is to clean up dead workers.
        self.registry.clean_up_dead_workers()

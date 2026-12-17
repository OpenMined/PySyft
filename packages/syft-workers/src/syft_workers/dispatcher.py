from syft_job.job_ref import JobRef

from .registry import WorkerRegistry


class JobDispatcher:
    """What the main node hands approved jobs to when workers are on.

    In claim mode the workers pick jobs themselves, so the dispatcher runs no
    jobs here; it only reaps workers whose heartbeat went stale. It satisfies
    the Dispatcher protocol that SyftJobRunner expects.
    """

    def __init__(self, registry: WorkerRegistry) -> None:
        self.registry = registry

    def dispatch(self, approved_jobs: list[JobRef]) -> None:
        # Claim mode: the workers claim the jobs, so approved_jobs is left to
        # them. The main node's one task is to reap dead workers.
        self.registry.handle_dead_workers()

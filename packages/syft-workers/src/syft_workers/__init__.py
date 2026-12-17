from .config import WorkersConfig
from .dispatcher import JobDispatcher
from .registry import WorkerRecord, WorkerRegistry

# JobWorker is not re-exported here on purpose: it lives in syft_workers.worker,
# which is the `python -m syft_workers.worker` entry point. Importing it here
# would load that module before -m runs it, which Python warns about.
__all__ = [
    "JobDispatcher",
    "WorkerRecord",
    "WorkerRegistry",
    "WorkersConfig",
]

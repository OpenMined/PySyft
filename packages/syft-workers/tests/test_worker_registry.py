"""The worker registry: records, liveness, and cleaning up dead workers."""

from datetime import datetime, timedelta, timezone
from pathlib import Path

from syft_job.client import JobClient
from syft_job.config import SyftJobConfig
from syft_job.job_runner import SyftJobRunner
from syft_job.models import JobStatus
from syft_job.submission import JobAssignment

from syft_workers import WorkerRecord, WorkerRegistry, WorkersConfig

DO_EMAIL = "do@test.org"
DS_EMAIL = "ds@test.org"

MAIN_PY = "print('hi')\n"


def _submit_and_approve_job(tmp_path: Path):
    """Submit and approve one job on a DO; return (registry, storage, ref)."""
    syftbox = tmp_path / "SyftBox"
    syftbox.mkdir()
    code_file = tmp_path / "main.py"
    code_file.write_text(MAIN_PY)

    do_config = SyftJobConfig(syftbox_folder=syftbox, current_user_email=DO_EMAIL)
    ds_config = SyftJobConfig(syftbox_folder=syftbox, current_user_email=DS_EMAIL)
    ds_client = JobClient(config=ds_config)
    do_client = JobClient(config=do_config)
    do_runner = SyftJobRunner(config=do_config)

    do_client.setup_ds_job_folder_as_do(DS_EMAIL)
    ds_client.submit_python_job(
        user=DO_EMAIL, code_path=str(code_file), job_name="test.job"
    )
    do_client.jobs[0].approve()

    storage = do_runner.manager
    ref = storage.find_submission_ref(DO_EMAIL, "test.job", DS_EMAIL)
    registry = WorkerRegistry(WorkersConfig(syftbox_folder=syftbox), storage)
    return registry, storage, ref


def _record(
    worker_id: str = "w1", name: str = "host-1", heartbeat_age_seconds: int = 0
) -> WorkerRecord:
    now = datetime.now(timezone.utc)
    return WorkerRecord(
        worker_id=worker_id,
        name=name,
        hostname="host",
        pid=1,
        started_at=now,
        heartbeat_at=now - timedelta(seconds=heartbeat_age_seconds),
    )


def _assign(storage, ref, worker_id: str) -> None:
    storage.claim_assignment(
        ref,
        JobAssignment(
            worker_id=worker_id,
            assigned_by="main",
            assigned_at=datetime.now(timezone.utc),
        ),
    )


def test_write_and_read_record(tmp_path: Path):
    registry, _, _ = _submit_and_approve_job(tmp_path)
    registry.write_record(_record(worker_id="w1"))

    records = registry.read_records()
    assert len(records) == 1
    assert records[0].worker_id == "w1"


def test_fresh_heartbeat_live_stale_dead(tmp_path: Path):
    registry, _, _ = _submit_and_approve_job(tmp_path)
    registry.write_record(_record(worker_id="live", heartbeat_age_seconds=0))
    registry.write_record(_record(worker_id="dead", heartbeat_age_seconds=120))

    assert {r.worker_id for r in registry.read_live_records()} == {"live"}
    assert {r.worker_id for r in registry.read_dead_records()} == {"dead"}


def test_dead_worker_before_start_frees_job(tmp_path: Path):
    registry, storage, ref = _submit_and_approve_job(tmp_path)
    _assign(storage, ref, "dead")
    registry.write_record(_record(worker_id="dead", heartbeat_age_seconds=120))
    assert storage.read_state(ref).status == JobStatus.APPROVED

    registry.clean_up_dead_workers()

    # The assignment is freed, the job stays approved, the record is cleaned up.
    assert storage.read_assignment(ref) is None
    assert storage.read_state(ref).status == JobStatus.APPROVED
    assert registry.read_records() == []


def test_dead_worker_while_running_fails_job(tmp_path: Path):
    registry, storage, ref = _submit_and_approve_job(tmp_path)
    _assign(storage, ref, "dead")
    state = storage.read_state(ref)
    state.status = JobStatus.RUNNING
    storage.write_state(ref, state)
    registry.write_record(
        _record(worker_id="dead", name="laptop-42", heartbeat_age_seconds=120)
    )

    registry.clean_up_dead_workers()

    assert storage.read_state(ref).status == JobStatus.FAILED
    # The worker-death reason is the job's review reason, not its stderr.
    assert "laptop-42" in storage.read_state(ref).review_reason
    assert registry.read_records() == []

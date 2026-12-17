"""Claim mode: workers claim approved jobs and run them, one owner per job."""

from datetime import datetime, timedelta, timezone
from pathlib import Path

from syft_job.client import JobClient
from syft_job.config import SyftJobConfig, protocol_dir_name
from syft_job.job_runner import SyftJobRunner
from syft_job.job_storage import JobStorage
from syft_job.migrations.registry import JOB_PROTOCOL_VERSION
from syft_job.submission import JobAssignment
from syft_perms import SyftPermContext

from syft_workers import JobDispatcher, WorkerRegistry, WorkersConfig
from syft_workers.registry import WorkerRecord
from syft_workers.worker import JobWorker

DO_EMAIL = "do@test.org"
DS_EMAIL = "ds@test.org"
PROTOCOL_DIR = protocol_dir_name(JOB_PROTOCOL_VERSION)

OK_PY = """\
import os

os.makedirs("outputs", exist_ok=True)
with open("outputs/result.txt", "w") as f:
    f.write("done")
"""


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _submit_and_approve(tmp_path: Path, job_names: list[str]) -> SyftJobConfig:
    """Submit and approve each named job on the DO; return the DO's job config."""
    syftbox = tmp_path / "SyftBox"
    syftbox.mkdir(exist_ok=True)
    code_file = tmp_path / "main.py"
    code_file.write_text(OK_PY)
    do_config = SyftJobConfig(syftbox_folder=syftbox, current_user_email=DO_EMAIL)
    ds_config = SyftJobConfig(syftbox_folder=syftbox, current_user_email=DS_EMAIL)
    do_client = JobClient(config=do_config)
    ds_client = JobClient(config=ds_config)

    do_client.setup_ds_job_folder_as_do(DS_EMAIL)
    for name in job_names:
        ds_client.submit_python_job(
            user=DO_EMAIL, code_path=str(code_file), job_name=name
        )
    for job in do_client.jobs:
        job.approve()
    return do_config


def _worker(do_config: SyftJobConfig, **kwargs) -> JobWorker:
    config = WorkersConfig(syftbox_folder=do_config.syftbox_folder)
    return JobWorker(config, do_config, **kwargs)


def test_dispatcher_for_syftbox_builds_claim_dispatcher(tmp_path):
    """for_syftbox builds a claim dispatcher that reuses the given storage."""
    syftbox = tmp_path / "SyftBox"
    syftbox.mkdir()
    storage = JobStorage(
        config=SyftJobConfig(syftbox_folder=syftbox, current_user_email=DO_EMAIL)
    )
    dispatcher = JobDispatcher.for_syftbox(syftbox, storage)
    assert dispatcher.registry.storage is storage
    assert dispatcher.registry.config.syftbox_folder == syftbox


def _jobs(do_config: SyftJobConfig) -> list:
    return JobClient(config=do_config).jobs


def _dead_record(worker_id: str) -> WorkerRecord:
    old = _now() - timedelta(seconds=120)
    return WorkerRecord(
        worker_id=worker_id,
        name=worker_id,
        hostname="host",
        pid=1,
        started_at=old,
        heartbeat_at=old,
    )


def _ds_can_read(do_config: SyftJobConfig, job_name: str, name: str) -> bool:
    ctx = SyftPermContext(datasite=do_config.syftbox_folder / DO_EMAIL)
    path = f"app_data/job/review/{DS_EMAIL}/{PROTOCOL_DIR}/{job_name}/{name}"
    return ctx.open(path).has_read_access(DS_EMAIL)


def test_claim_two_workers_one_runs_job(tmp_path: Path):
    do_config = _submit_and_approve(tmp_path, ["test.job"])
    w1 = _worker(do_config, worker_id="w1")
    w2 = _worker(do_config, worker_id="w2")

    w1.run_once()
    w2.run_once()

    # One worker ran the job, and one assignment names it.
    assert w1.jobs_run + w2.jobs_run == 1
    assert _jobs(do_config)[0].status == "done"
    ref = JobStorage(config=do_config).find_submission_ref(
        DO_EMAIL, "test.job", DS_EMAIL
    )
    assert JobStorage(config=do_config).read_assignment(ref).worker_id in {"w1", "w2"}


def test_worker_stops_after_max_jobs(tmp_path: Path):
    do_config = _submit_and_approve(tmp_path, ["a.job", "b.job"])
    worker = _worker(do_config, max_jobs=1)

    worker.run_once()

    assert worker.jobs_run == 1
    assert sorted(job.status for job in _jobs(do_config)) == ["approved", "done"]


def test_worker_results_reach_ds(tmp_path: Path):
    do_config = _submit_and_approve(tmp_path, ["test.job"])
    worker = _worker(do_config, share_outputs_with_submitter=True)

    worker.run_once()

    job = _jobs(do_config)[0]
    assert job.status == "done"
    result = next(p for p in job.output_paths if p.name == "result.txt")
    assert result.read_text().strip() == "done"
    assert _ds_can_read(do_config, "test.job", "outputs")


def test_inline_skips_job_assigned_to_worker(tmp_path: Path):
    do_config = _submit_and_approve(tmp_path, ["test.job"])
    storage = JobStorage(config=do_config)
    ref = storage.find_submission_ref(DO_EMAIL, "test.job", DS_EMAIL)
    # A worker has claimed the job but not finished it.
    storage.create_assignment(
        ref,
        JobAssignment(worker_id="w1", assigned_by="worker", assigned_at=_now()),
    )

    # The main node runs synchronously on the same SyftBox.
    SyftJobRunner(config=do_config).process_approved_jobs(
        stream_output=False, timeout=60
    )

    # The in-line runner did not run the worker's job.
    assert _jobs(do_config)[0].status == "approved"
    assert storage.read_assignment(ref).worker_id == "w1"


def test_main_node_with_dispatcher_runs_no_jobs(tmp_path: Path):
    do_config = _submit_and_approve(tmp_path, ["test.job"])
    runner = SyftJobRunner(config=do_config)
    registry = WorkerRegistry(
        WorkersConfig(syftbox_folder=do_config.syftbox_folder), runner.manager
    )
    runner.dispatcher = JobDispatcher(registry)

    runner.process_approved_jobs(stream_output=False, timeout=60)

    # Workers run the jobs; the main node leaves it approved.
    assert _jobs(do_config)[0].status == "approved"


def test_dispatcher_reaps_dead_workers(tmp_path: Path):
    do_config = _submit_and_approve(tmp_path, ["test.job"])
    runner = SyftJobRunner(config=do_config)
    registry = WorkerRegistry(
        WorkersConfig(syftbox_folder=do_config.syftbox_folder), runner.manager
    )
    ref = runner.manager.find_submission_ref(DO_EMAIL, "test.job", DS_EMAIL)
    runner.manager.create_assignment(
        ref,
        JobAssignment(worker_id="dead", assigned_by="worker", assigned_at=_now()),
    )
    registry.write_record(_dead_record("dead"))
    runner.dispatcher = JobDispatcher(registry)

    runner.process_approved_jobs(stream_output=False, timeout=60)

    # The dead worker's claim on the approved job is freed.
    assert runner.manager.read_assignment(ref) is None

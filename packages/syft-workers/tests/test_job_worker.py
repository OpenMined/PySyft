"""JobWorker: in claim mode workers race to claim jobs; in assign mode each
worker runs only the jobs the dispatcher assigned to it."""

from datetime import datetime, timedelta, timezone
from pathlib import Path

from syft_job.client import JobClient
from syft_job.config import SyftJobConfig, protocol_dir_name
from syft_job.job_ref import JobRef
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
    for job_name in job_names:
        ds_client.submit_python_job(
            user=DO_EMAIL, code_path=str(code_file), job_name=job_name
        )
    for job in do_client.jobs:
        job.approve()
    return do_config


def _worker(do_config: SyftJobConfig, **kwargs) -> JobWorker:
    workers_config = WorkersConfig(syftbox_folder=do_config.syftbox_folder)
    return JobWorker(workers_config, do_config, **kwargs)


def _assign_worker(do_config: SyftJobConfig, **kwargs) -> JobWorker:
    workers_config = WorkersConfig(
        syftbox_folder=do_config.syftbox_folder, job_selection="assign"
    )
    return JobWorker(workers_config, do_config, **kwargs)


def _assign(do_config: SyftJobConfig, job_name: str, worker_id: str) -> None:
    """Write the assignment the dispatcher would write, naming ``worker_id``."""
    storage = JobStorage(config=do_config)
    ref = storage.find_submission_ref(DO_EMAIL, job_name, DS_EMAIL)
    storage.claim_assignment(
        ref,
        JobAssignment(worker_id=worker_id, assigned_by="main", assigned_at=_now()),
    )


def _assign_dispatcher(runner: SyftJobRunner) -> JobDispatcher:
    """A dispatcher in assign mode, sharing the runner's job storage."""
    registry = WorkerRegistry(
        WorkersConfig(
            syftbox_folder=runner.manager.config.syftbox_folder, job_selection="assign"
        ),
        runner.manager,
    )
    return JobDispatcher(registry)


def _live_record(worker_id: str) -> WorkerRecord:
    now = _now()
    return WorkerRecord(
        worker_id=worker_id,
        name=worker_id,
        hostname="host",
        pid=1,
        started_at=now,
        heartbeat_at=now,
    )


def _submission_ref(do_config: SyftJobConfig, job_name: str) -> JobRef:
    return JobStorage(config=do_config).find_submission_ref(
        DO_EMAIL, job_name, DS_EMAIL
    )


def test_dispatcher_for_syftbox_builds_claim_dispatcher(tmp_path):
    """for_syftbox builds a claim dispatcher that reuses the given storage."""
    syftbox = tmp_path / "SyftBox"
    syftbox.mkdir()
    storage = JobStorage(
        config=SyftJobConfig(syftbox_folder=syftbox, current_user_email=DO_EMAIL)
    )
    dispatcher = JobDispatcher.for_syftbox(syftbox, storage)
    assert dispatcher.registry.job_storage is storage
    assert dispatcher.registry.workers_config.syftbox_folder == syftbox


def _jobs(do_config: SyftJobConfig) -> list:
    return JobClient(config=do_config).jobs


def _dead_record(worker_id: str) -> WorkerRecord:
    stale_time = _now() - timedelta(seconds=120)
    return WorkerRecord(
        worker_id=worker_id,
        name=worker_id,
        hostname="host",
        pid=1,
        started_at=stale_time,
        heartbeat_at=stale_time,
    )


def _ds_can_read(do_config: SyftJobConfig, job_name: str, entry_name: str) -> bool:
    ctx = SyftPermContext(datasite=do_config.syftbox_folder / DO_EMAIL)
    path = f"app_data/job/review/{DS_EMAIL}/{PROTOCOL_DIR}/{job_name}/{entry_name}"
    return ctx.open(path).has_read_access(DS_EMAIL)


def test_claim_two_workers_one_runs_job(tmp_path: Path):
    do_config = _submit_and_approve(tmp_path, ["test.job"])
    w1 = _worker(do_config, worker_id="w1")
    w2 = _worker(do_config, worker_id="w2")

    w1.run_ready_jobs()
    w2.run_ready_jobs()

    # One worker ran the job, and one assignment names it.
    assert w1.jobs_run_count + w2.jobs_run_count == 1
    assert _jobs(do_config)[0].status == "done"
    ref = JobStorage(config=do_config).find_submission_ref(
        DO_EMAIL, "test.job", DS_EMAIL
    )
    assert JobStorage(config=do_config).read_assignment(ref).worker_id in {"w1", "w2"}


def test_worker_stops_after_max_jobs(tmp_path: Path):
    do_config = _submit_and_approve(tmp_path, ["a.job", "b.job"])
    worker = _worker(do_config, max_jobs=1)

    worker.run_ready_jobs()

    assert worker.jobs_run_count == 1
    assert sorted(job.status for job in _jobs(do_config)) == ["approved", "done"]


def test_worker_results_reach_ds(tmp_path: Path):
    do_config = _submit_and_approve(tmp_path, ["test.job"])
    worker = _worker(do_config, share_outputs_with_submitter=True)

    worker.run_ready_jobs()

    job = _jobs(do_config)[0]
    assert job.status == "done"
    result = next(p for p in job.output_paths if p.name == "result.txt")
    assert result.read_text().strip() == "done"
    assert _ds_can_read(do_config, "test.job", "outputs")


def test_runner_with_workers_runs_no_jobs(tmp_path: Path):
    do_config = _submit_and_approve(tmp_path, ["test.job"])
    runner = SyftJobRunner(config=do_config)
    registry = WorkerRegistry(
        WorkersConfig(syftbox_folder=do_config.syftbox_folder), runner.manager
    )
    runner.dispatcher = JobDispatcher(registry)

    runner.process_approved_jobs(stream_output=False, timeout=60)

    # Workers run the jobs; the main node leaves it approved.
    assert _jobs(do_config)[0].status == "approved"


def test_runner_cleans_up_dead_workers(tmp_path: Path):
    do_config = _submit_and_approve(tmp_path, ["test.job"])
    runner = SyftJobRunner(config=do_config)
    registry = WorkerRegistry(
        WorkersConfig(syftbox_folder=do_config.syftbox_folder), runner.manager
    )
    ref = runner.manager.find_submission_ref(DO_EMAIL, "test.job", DS_EMAIL)
    runner.manager.claim_assignment(
        ref,
        JobAssignment(worker_id="dead", assigned_by="worker", assigned_at=_now()),
    )
    registry.write_record(_dead_record("dead"))
    runner.dispatcher = JobDispatcher(registry)

    runner.process_approved_jobs(stream_output=False, timeout=60)

    # The dead worker's claim on the approved job is freed.
    assert runner.manager.read_assignment(ref) is None


def test_assign_worker_runs_job_assigned_to_it(tmp_path: Path):
    do_config = _submit_and_approve(tmp_path, ["test.job"])
    _assign(do_config, "test.job", "w1")
    worker = _assign_worker(do_config, worker_id="w1")

    worker.run_ready_jobs()

    assert worker.jobs_run_count == 1
    assert _jobs(do_config)[0].status == "done"


def test_assign_worker_skips_job_assigned_to_other(tmp_path: Path):
    do_config = _submit_and_approve(tmp_path, ["test.job"])
    _assign(do_config, "test.job", "other")
    worker = _assign_worker(do_config, worker_id="w1")

    worker.run_ready_jobs()

    assert worker.jobs_run_count == 0
    assert _jobs(do_config)[0].status == "approved"


def test_assign_worker_ignores_unassigned_job(tmp_path: Path):
    do_config = _submit_and_approve(tmp_path, ["test.job"])
    worker = _assign_worker(do_config, worker_id="w1")

    worker.run_ready_jobs()

    # A worker in assign mode never self-assigns; it waits for the dispatcher.
    assert worker.jobs_run_count == 0
    assert _jobs(do_config)[0].status == "approved"
    ref = JobStorage(config=do_config).find_submission_ref(
        DO_EMAIL, "test.job", DS_EMAIL
    )
    assert JobStorage(config=do_config).read_assignment(ref) is None


def test_assign_dispatcher_assigns_job_to_live_worker(tmp_path: Path):
    do_config = _submit_and_approve(tmp_path, ["test.job"])
    runner = SyftJobRunner(config=do_config)
    dispatcher = _assign_dispatcher(runner)
    dispatcher.registry.write_record(_live_record("w1"))

    dispatcher.dispatch([_submission_ref(do_config, "test.job")])

    assert (
        runner.manager.read_assignment(_submission_ref(do_config, "test.job")).worker_id
        == "w1"
    )


def test_assign_dispatcher_distributes_jobs_across_workers(tmp_path: Path):
    do_config = _submit_and_approve(tmp_path, ["a.job", "b.job"])
    runner = SyftJobRunner(config=do_config)
    dispatcher = _assign_dispatcher(runner)
    dispatcher.registry.write_record(_live_record("w1"))
    dispatcher.registry.write_record(_live_record("w2"))

    dispatcher.dispatch(
        [_submission_ref(do_config, "a.job"), _submission_ref(do_config, "b.job")]
    )

    assigned_to = {
        runner.manager.read_assignment(_submission_ref(do_config, name)).worker_id
        for name in ("a.job", "b.job")
    }
    assert assigned_to == {"w1", "w2"}


def test_assign_dispatcher_skips_already_assigned_job(tmp_path: Path):
    do_config = _submit_and_approve(tmp_path, ["test.job"])
    _assign(do_config, "test.job", "other")
    runner = SyftJobRunner(config=do_config)
    dispatcher = _assign_dispatcher(runner)
    dispatcher.registry.write_record(_live_record("w1"))

    dispatcher.dispatch([_submission_ref(do_config, "test.job")])

    # The job keeps the worker it was already assigned to.
    assert (
        runner.manager.read_assignment(_submission_ref(do_config, "test.job")).worker_id
        == "other"
    )


def test_assign_dispatcher_leaves_job_when_no_live_worker(tmp_path: Path):
    do_config = _submit_and_approve(tmp_path, ["test.job"])
    runner = SyftJobRunner(config=do_config)
    dispatcher = _assign_dispatcher(runner)

    dispatcher.dispatch([_submission_ref(do_config, "test.job")])

    assert (
        runner.manager.read_assignment(_submission_ref(do_config, "test.job")) is None
    )


def test_assign_mode_dispatcher_assigns_and_worker_runs(tmp_path: Path):
    """End to end: the main node assigns an approved job and its worker runs it."""
    do_config = _submit_and_approve(tmp_path, ["test.job"])
    worker = _assign_worker(do_config, share_outputs_with_submitter=True)
    runner = SyftJobRunner(config=do_config)
    runner.dispatcher = JobDispatcher.for_syftbox(
        do_config.syftbox_folder, runner.manager, job_selection="assign"
    )

    # The main node assigns the approved job to the live worker, which then runs it.
    runner.process_approved_jobs(stream_output=False, timeout=60)
    worker.run_ready_jobs()

    job = _jobs(do_config)[0]
    assert job.status == "done"
    assert runner.manager.read_assignment(
        _submission_ref(do_config, "test.job")
    ).worker_id == (worker.record.worker_id)
    assert _ds_can_read(do_config, "test.job", "outputs")

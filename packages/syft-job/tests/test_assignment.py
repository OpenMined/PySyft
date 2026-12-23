"""The one-owner assignment that stops an approved job from running twice."""

from datetime import datetime, timezone
from pathlib import Path

from syft_job.client import JobClient
from syft_job.config import SyftJobConfig
from syft_job.job_runner import SyftJobRunner
from syft_job.submission import INLINE_WORKER_ID, JobAssignment

DO_EMAIL = "do@test.org"
DS_EMAIL = "ds@test.org"

MAIN_PY = """\
import os

os.makedirs("outputs", exist_ok=True)
with open("outputs/result.txt", "w") as f:
    f.write("done")
"""


def _submit_and_approve_job(tmp_path: Path):
    """Submit one job from DS to DO and approve it; return (do_client, runner, ref)."""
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

    job = do_client.jobs[0]
    job.approve()
    assert job.status == "approved"

    ref = do_runner.manager.find_submission_ref(DO_EMAIL, "test.job", DS_EMAIL)
    return do_client, do_runner, ref


def _inline_assignment() -> JobAssignment:
    return JobAssignment(
        worker_id=INLINE_WORKER_ID,
        assigned_by="inline",
        assigned_at=datetime.now(timezone.utc),
    )


def test_second_assignment_claim_fails(tmp_path: Path):
    _, do_runner, ref = _submit_and_approve_job(tmp_path)

    assert do_runner.manager.claim_assignment(ref, _inline_assignment()) is True
    # A second create finds the file already there and loses.
    assert do_runner.manager.claim_assignment(ref, _inline_assignment()) is False


def test_process_approved_skips_already_assigned_job(tmp_path: Path):
    do_client, do_runner, ref = _submit_and_approve_job(tmp_path)
    # Another data owner process already owns the job.
    do_runner.manager.claim_assignment(ref, _inline_assignment())

    do_runner.process_approved_jobs(stream_output=False, timeout=60)

    # The job never ran: still approved.
    assert do_client.jobs[0].status == "approved"


def test_process_approved_runs_and_records_assignment(tmp_path: Path):
    do_client, do_runner, ref = _submit_and_approve_job(tmp_path)
    assert do_runner.manager.read_assignment(ref) is None

    do_runner.process_approved_jobs(stream_output=False, timeout=60)

    assert do_client.jobs[0].status == "done"
    assignment = do_runner.manager.read_assignment(ref)
    assert assignment is not None
    assert assignment.assigned_by == "inline"


def test_run_job_by_name_records_assignment(tmp_path: Path):
    do_client, do_runner, ref = _submit_and_approve_job(tmp_path)
    assert do_runner.manager.read_assignment(ref) is None

    do_runner.run_job_by_name("test.job", DS_EMAIL, stream_output=False, timeout=60)

    # Running by name now claims too, so the approve and email_approve daemons
    # cannot both run the job.
    assert do_client.jobs[0].status == "done"
    assert do_runner.manager.read_assignment(ref) is not None


def test_run_job_by_name_skips_already_claimed_job(tmp_path: Path):
    do_client, do_runner, ref = _submit_and_approve_job(tmp_path)
    # Another data owner process (or a worker) already owns the job.
    do_runner.manager.claim_assignment(ref, _inline_assignment())

    do_runner.run_job_by_name("test.job", DS_EMAIL, stream_output=False, timeout=60)

    # The job never ran: still approved, and the first owner's claim is intact.
    assert do_client.jobs[0].status == "approved"
    assert do_runner.manager.read_assignment(ref) is not None


def test_claim_released_when_job_never_starts(tmp_path: Path, monkeypatch):
    do_client, do_runner, ref = _submit_and_approve_job(tmp_path)
    # A local copy error leaves the job approved without running it.
    monkeypatch.setattr(do_runner, "_execute_job_and_policies", lambda *a, **k: False)

    do_runner.process_approved_jobs(stream_output=False, timeout=60)

    # The claim is released, so the next cycle can retry the still-approved job.
    assert do_client.jobs[0].status == "approved"
    assert do_runner.manager.read_assignment(ref) is None


def test_rerun_clears_assignment(tmp_path: Path):
    do_client, do_runner, ref = _submit_and_approve_job(tmp_path)
    do_runner.process_approved_jobs(stream_output=False, timeout=60)
    assert do_runner.manager.read_assignment(ref) is not None

    do_client.jobs[0].rerun()

    assert do_runner.manager.read_assignment(ref) is None
    # The rerun can claim it again.
    assert do_runner.manager.claim_assignment(ref, _inline_assignment()) is True

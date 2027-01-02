"""What a job prints, and the processes it leaves behind, must not fail the job."""

import time
from pathlib import Path

import pytest
from syft_job.client import JobClient
from syft_job.config import SyftJobConfig
from syft_job.job import JobInfo
from syft_job.job_runner import SyftJobRunner

DO_EMAIL = "do@test.org"
DS_EMAIL = "ds@test.org"
WRITE_RESULT = "echo done > code/outputs/result.txt\n"


@pytest.fixture(params=[True, False], ids=["streamed", "not_streamed"])
def stream_output(request: pytest.FixtureRequest) -> bool:
    return request.param


def run_bash_job(
    tmp_path: Path, script: str, stream_output: bool, timeout: int = 20
) -> JobInfo:
    """Submit, approve and run ``script``, and return the finished job."""
    do_config = SyftJobConfig(syftbox_folder=tmp_path, current_user_email=DO_EMAIL)
    ds_config = SyftJobConfig(syftbox_folder=tmp_path, current_user_email=DS_EMAIL)
    JobClient(config=ds_config).submit_bash_job(DO_EMAIL, script, "test.job")
    do_client = JobClient(config=do_config)
    do_client.jobs["test.job"].approve()
    SyftJobRunner(config=do_config).process_approved_jobs(
        stream_output=stream_output, timeout=timeout
    )
    return do_client.jobs["test.job"]


def read_log(job: JobInfo, log_file: str = "stdout.txt") -> str:
    return (job.job_review_path / log_file).read_text(encoding="utf-8")


def assert_done_with_result(job: JobInfo) -> None:
    assert job.status == "done"
    assert (job.job_review_path / "outputs" / "result.txt").read_text() == "done\n"


@pytest.mark.parametrize("log_file", ["stdout.txt", "stderr.txt"])
def test_invalid_utf8_replaced_in_log(tmp_path, stream_output, log_file):
    redirect = " >&2" if log_file == "stderr.txt" else ""
    script = f"printf 'caf\\xe9 ok\\n'{redirect}\n{WRITE_RESULT}"

    job = run_bash_job(tmp_path, script, stream_output)

    assert_done_with_result(job)
    assert read_log(job, log_file) == "caf\ufffd ok\n"


def test_character_split_across_writes(tmp_path, stream_output):
    script = f"printf '\\xe2'; sleep 0.5; printf '\\x82\\xac\\n'\n{WRITE_RESULT}"

    job = run_bash_job(tmp_path, script, stream_output)

    assert_done_with_result(job)
    assert read_log(job) == "€\n"


def test_background_process_does_not_hold_job(tmp_path, stream_output):
    """The background process keeps the job's stdout open after run.sh exits."""
    start = time.monotonic()

    job = run_bash_job(tmp_path, f"{WRITE_RESULT}sleep 8 &\necho end", stream_output)

    assert time.monotonic() - start < 5
    assert_done_with_result(job)
    assert read_log(job) == "end\n"


def test_endless_background_output_does_not_hold_job(tmp_path, stream_output):
    script = f"{WRITE_RESULT}timeout 4 yes &\nsleep 0.2"
    start = time.monotonic()

    job = run_bash_job(tmp_path, script, stream_output)

    assert time.monotonic() - start < 3
    assert_done_with_result(job)


def test_large_output_kept_complete(tmp_path, stream_output):
    script = f"seq 1 200000\n{WRITE_RESULT}"

    job = run_bash_job(tmp_path, script, stream_output)

    assert_done_with_result(job)
    assert read_log(job).splitlines() == [str(n) for n in range(1, 200001)]


def test_line_endings_become_newlines(tmp_path, stream_output):
    job = run_bash_job(tmp_path, "printf '10%%\\r20%%\\r\\nend\\r'", stream_output)

    with open(job.job_review_path / "stdout.txt", newline="") as f:
        assert f.read() == "10%\n20%\nend\n"


def test_timeout_keeps_output_before_marker(tmp_path, stream_output):
    job = run_bash_job(tmp_path, "printf working; sleep 10", stream_output, timeout=1)

    assert job.status == "failed"
    assert read_log(job) == "working\n--- PROCESS TIMED OUT ---\n"
    assert read_log(job, "returncode.txt") == "-1"


def test_job_killed_when_log_write_fails(tmp_path, monkeypatch):
    """A job whose log can't be written must not run on without a timeout."""
    marker = tmp_path / "still_running"

    def fail_to_print(*args, **kwargs):
        if "first" in str(args):
            raise OSError("no space left")

    monkeypatch.setattr("builtins.print", fail_to_print)
    job = run_bash_job(tmp_path, f"echo first; sleep 2; touch {marker}", True)
    time.sleep(2.5)

    assert job.status == "failed"
    assert not marker.exists()

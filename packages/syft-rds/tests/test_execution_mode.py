"""The DO client wires a worker dispatcher only when execution_mode is 'workers'."""

from pathlib import Path

from syft_job.config import SyftJobConfig
from syft_rds.client import _build_do_job_runner
from syft_workers import JobDispatcher


def _do_config(tmp_path: Path, **kwargs) -> SyftJobConfig:
    syftbox = tmp_path / "SyftBox"
    syftbox.mkdir()
    return SyftJobConfig(
        syftbox_folder=syftbox, current_user_email="do@test.org", **kwargs
    )


def test_inline_mode_leaves_runner_without_dispatcher(tmp_path):
    runner = _build_do_job_runner(_do_config(tmp_path), has_do_role=True)
    assert runner is not None
    assert runner.dispatcher is None


def test_workers_mode_attaches_dispatcher_reusing_storage(tmp_path):
    config = _do_config(tmp_path, execution_mode="workers")
    runner = _build_do_job_runner(config, has_do_role=True)
    assert isinstance(runner.dispatcher, JobDispatcher)
    # The dispatcher reuses the runner's storage, so job state has one owner.
    assert runner.dispatcher.registry.job_storage is runner.manager


def test_no_do_role_builds_no_runner(tmp_path):
    config = _do_config(tmp_path, execution_mode="workers")
    assert _build_do_job_runner(config, has_do_role=False) is None


def test_workers_mode_defaults_dispatcher_to_claim(tmp_path):
    config = _do_config(tmp_path, execution_mode="workers")
    runner = _build_do_job_runner(config, has_do_role=True)
    assert runner.dispatcher.registry.workers_config.job_selection == "claim"


def test_job_selection_assign_reaches_dispatcher(tmp_path):
    config = _do_config(tmp_path, execution_mode="workers", job_selection="assign")
    runner = _build_do_job_runner(config, has_do_role=True)
    assert runner.dispatcher.registry.workers_config.job_selection == "assign"

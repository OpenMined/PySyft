"""SyftJobConfig settings, including the execution-mode switch."""

from pathlib import Path

import pytest
from syft_job.config import EXECUTION_MODE_ENV, SyftJobConfig, execution_mode_from_env


def _config(tmp_path: Path, **kwargs) -> SyftJobConfig:
    return SyftJobConfig(
        syftbox_folder=tmp_path, current_user_email="do@test.org", **kwargs
    )


def test_execution_mode_defaults_to_inline(tmp_path, monkeypatch):
    monkeypatch.delenv(EXECUTION_MODE_ENV, raising=False)
    assert _config(tmp_path).execution_mode == "inline"


def test_execution_mode_set_explicitly(tmp_path):
    assert _config(tmp_path, execution_mode="workers").execution_mode == "workers"


def test_execution_mode_read_from_env(tmp_path, monkeypatch):
    monkeypatch.setenv(EXECUTION_MODE_ENV, "workers")
    assert _config(tmp_path).execution_mode == "workers"


def test_execution_mode_from_env_rejects_unknown_value(monkeypatch):
    monkeypatch.setenv(EXECUTION_MODE_ENV, "nonsense")
    with pytest.raises(ValueError, match="must be 'inline' or 'workers'"):
        execution_mode_from_env()

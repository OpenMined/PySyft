"""Layer 3 of a login: each transport signs in first, and the steps that
change the local state run before the build, which loads that state."""

from unittest.mock import MagicMock

from syft.sync import client_setup
from syft.sync.client_setup import prepare_client, start_client
from syft.sync.connections.drive.drive_login import DriveLogin

EMAIL = "do@example.com"


def test_start_client_signs_in_then_changes_state_then_builds(tmp_path, monkeypatch):
    steps = []

    def record(step, result=None):
        def fake_step(*args, **kwargs):
            steps.append(step)
            return result

        return fake_step

    monkeypatch.setattr(DriveLogin, "sign_in", record("sign in"))
    monkeypatch.setattr(DriveLogin, "check_versions", record("check versions", False))
    monkeypatch.setattr(client_setup, "_import_key_file", record("import keys"))
    sync_engine = MagicMock()
    sync_engine.start_connections = record("start connections")
    monkeypatch.setattr(
        client_setup.SyftboxManager, "from_config", record("build", sync_engine)
    )
    monkeypatch.setattr(client_setup, "_init_client_login", record("publish, sync"))
    login_config = prepare_client(
        email=EMAIL, token_path=tmp_path / "token.json", has_do_role=True
    )

    start_client(login_config, wrap_engine=record("wrap client"))

    expected_steps = [
        "sign in",
        "check versions",
        "import keys",
        "build",
        "wrap client",
        "start connections",
        "publish, sync",
    ]
    assert steps == expected_steps

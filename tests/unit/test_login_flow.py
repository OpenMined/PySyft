"""Layer 3 of a login: each transport signs in first, and the steps that
change the local state run before the build, which loads that state."""

from pathlib import Path
from unittest.mock import MagicMock

from syft.sync import login_flow
from syft.sync.login_flow import prepare_login_config, build_and_start_client
from syft.sync.connections.drive.drive_cached_client import DriveCachedClient
from syft.sync.connections.drive.drive_login import DriveLogin
from syft.sync.connections.drive.drive_peering import DrivePeeringConnection
from syft.sync.connections.drive.mock_drive_service import (
    MockDriveBackingStore,
    MockDriveService,
)
from syft.sync.login import login_do

EMAIL = "do@example.com"


def test_build_and_start_client_signs_in_then_changes_state_then_builds(
    tmp_path, monkeypatch
):
    steps = []

    def record(step, result=None):
        def fake_step(*args, **kwargs):
            steps.append(step)
            return result

        return fake_step

    monkeypatch.setattr(DriveLogin, "sign_in", record("sign in"))
    monkeypatch.setattr(
        DriveLogin, "handle_version_mismatches", record("check versions", False)
    )
    monkeypatch.setattr(login_flow, "_import_key_file", record("import keys"))
    sync_engine = MagicMock()
    sync_engine.start_connections = record("start connections")
    monkeypatch.setattr(
        login_flow.SyftboxManager, "from_config", record("build", sync_engine)
    )
    monkeypatch.setattr(login_flow, "_init_client_login", record("publish, sync"))
    login_config = prepare_login_config(
        email=EMAIL, token_path=tmp_path / "token.json", has_do_role=True
    )

    build_and_start_client(login_config, wrap_engine=record("wrap client"))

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


def test_drive_login_on_mock_drive_publishes_peer_info(tmp_path, monkeypatch):
    backing_store = MockDriveBackingStore()

    def from_token_path(email, token_path):
        return DriveCachedClient.from_service(
            email, MockDriveService(backing_store, email)
        )

    monkeypatch.setattr(DriveCachedClient, "from_token_path", from_token_path)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)

    login_do(EMAIL, token_path=tmp_path / "token.json")

    peering = DrivePeeringConnection(from_token_path(EMAIL, None))
    assert peering.read_own_peer_info() is not None

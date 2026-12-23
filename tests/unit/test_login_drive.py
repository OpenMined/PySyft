"""Login over Google Drive: the token path reaches the Drive connection, and the
version check gives the repair flag."""

from syft.sync import login
from syft.sync.connections.config import ConnectionRouterConfig
from syft.sync.connections.drive.grdrive_config import GdriveConnectionConfig
from syft.sync.environments.environment import Environment

EMAIL = "do@example.com"


def test_drive_login_target_holds_token_path(tmp_path, monkeypatch):
    monkeypatch.setattr(login, "check_env", lambda: Environment.JUPYTER)
    token_path = tmp_path / "token.json"

    target = login._resolve_login_target(
        EMAIL, token_path, login.TransportMode.DRIVE_ONLY, use_webrtc_turn_relay=False
    )

    drive_config = GdriveConnectionConfig(email=EMAIL, token_path=token_path)
    expected = ConnectionRouterConfig.one_connection(drive_config)
    assert target.connection_router_config == expected


def test_drive_version_check_gives_repair_flag(tmp_path, monkeypatch):
    checked_logins = []

    def check_versions(email, token_path):
        checked_logins.append((email, token_path))
        return True

    monkeypatch.setattr(
        login, "handle_potential_version_mismatches_on_login", check_versions
    )
    token_path = tmp_path / "token.json"
    drive_config = GdriveConnectionConfig(email=EMAIL, token_path=token_path)
    drive_router_config = ConnectionRouterConfig.one_connection(drive_config)
    target = login.LoginTarget(EMAIL, drive_router_config)

    repair_pending = login._maybe_check_drive_versions(target)

    assert repair_pending is True
    assert checked_logins == [(EMAIL, token_path)]

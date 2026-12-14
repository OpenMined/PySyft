"""Login over Google Drive: the token path reaches the Drive connection."""

from syft.sync import login
from syft.sync.connections.drive.grdrive_config import GdriveConnectionConfig
from syft.sync.environments.environment import Environment

EMAIL = "do@example.com"


def test_drive_login_target_holds_token_path(tmp_path, monkeypatch):
    monkeypatch.setattr(login, "check_env", lambda: Environment.JUPYTER)
    monkeypatch.setattr(
        login,
        "handle_potential_version_mismatches_on_login",
        lambda email, token_path: False,
    )
    token_path = tmp_path / "token.json"

    target = login._resolve_login_target(EMAIL, token_path, webrtc=False)

    expected = GdriveConnectionConfig(email=EMAIL, token_path=token_path)
    assert target.connection_config == expected

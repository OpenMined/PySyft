"""Login over Google Drive: the token path reaches the Drive connection, the
version check gives the repair flag, and a Colab login with no email takes the
email of the Google account."""

from syft.sync import login
from syft.sync.login_flow import prepare_login_config
from syft.sync.connections.drive import drive_login
from syft.sync.connections.config import ConnectionRouterConfig
from syft.sync.connections.drive.grdrive_config import GdriveConnectionConfig
from syft.sync.environments.environment import Environment

EMAIL = "do@example.com"


def test_drive_login_config_holds_token_path(tmp_path):
    token_path = tmp_path / "token.json"

    login_config = prepare_login_config(
        email=EMAIL, token_path=token_path, has_do_role=True, drive_only=True
    )

    drive_config = GdriveConnectionConfig(email=EMAIL, token_path=token_path)
    expected = ConnectionRouterConfig.one_connection(drive_config)
    assert login_config.manager_config.connection_router_config == expected


def test_drive_version_check_gives_repair_flag(tmp_path, monkeypatch):
    checked_logins = []

    def handle_version_mismatches(email, token_path, local_syftbox_path):
        checked_logins.append((email, token_path, local_syftbox_path))
        return True

    monkeypatch.setattr(
        drive_login,
        "handle_potential_version_mismatches_on_login",
        handle_version_mismatches,
    )
    token_path = tmp_path / "token.json"
    login_config = prepare_login_config(
        email=EMAIL, token_path=token_path, has_do_role=True
    )

    repair_pending = login_config.peering_login().handle_version_mismatches()

    assert repair_pending is True
    syftbox_folder = login_config.manager_config.syftbox_folder
    assert checked_logins == [(EMAIL, token_path, syftbox_folder)]


def test_colab_login_without_email_takes_google_account(monkeypatch):
    monkeypatch.setattr(login, "check_env", lambda: Environment.COLAB)
    monkeypatch.setattr(login, "get_email_colab", lambda: EMAIL)

    assert login._maybe_fetch_colab_email(None, webrtc_only=False) == EMAIL

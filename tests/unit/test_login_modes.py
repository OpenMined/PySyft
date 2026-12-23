"""The transport mode of a login: the flags select one mode, and the
webrtc_with_drive mode puts WebRTC and Google Drive in one router config."""

import pytest

from syft.sync import login
from syft.sync.connections.config import ConnectionRouterConfig
from syft.sync.connections.drive.grdrive_config import GdriveConnectionConfig
from syft.sync.connections.webrtc.webrtc_config import WebRTCConfig
from syft.sync.environments.environment import Environment

EMAIL = "do@example.com"
PROJECT_ID = "syft-test"
API_KEY = "test-api-key"


def test_login_with_no_mode_uses_drive():
    assert login._transport_mode(False, False, False) == login.TransportMode.DRIVE_ONLY


def test_login_with_two_modes_raises():
    with pytest.raises(ValueError, match="got webrtc_only, webrtc_with_drive"):
        login._transport_mode(
            drive_only=False, webrtc_only=True, webrtc_with_drive=True
        )


def test_webrtc_with_drive_login_target_uses_both(tmp_path, monkeypatch):
    monkeypatch.setattr(login, "check_env", lambda: Environment.JUPYTER)
    monkeypatch.setenv("SYFT_FIREBASE_PROJECT_ID", PROJECT_ID)
    monkeypatch.setenv("SYFT_FIREBASE_API_KEY", API_KEY)
    monkeypatch.delenv("SYFT_FIREBASE_EMULATOR_HOST", raising=False)
    token_path = tmp_path / "token.json"

    target = login._resolve_login_target(
        EMAIL, token_path, login.TransportMode.WEBRTC_WITH_DRIVE, False
    )

    webrtc_config = WebRTCConfig(
        firebase_project_id=PROJECT_ID, firebase_api_key=API_KEY
    )
    drive_config = GdriveConnectionConfig(email=EMAIL, token_path=token_path)
    expected = ConnectionRouterConfig.webrtc_with_drive(webrtc_config, drive_config)
    assert target.connection_router_config == expected

"""The transport mode of a login: the flags select one mode, and the combined
mode puts WebRTC and Google Drive in one router config."""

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
    assert login._transport_mode(False, False, False) == login.TransportMode.PURE_DRIVE


def test_login_with_two_modes_raises():
    with pytest.raises(ValueError, match="got pure_webrtc, combined_webrtc_drive"):
        login._transport_mode(
            pure_drive=False, pure_webrtc=True, combined_webrtc_drive=True
        )


def test_combined_login_target_uses_webrtc_and_drive(tmp_path, monkeypatch):
    monkeypatch.setattr(login, "check_env", lambda: Environment.JUPYTER)
    monkeypatch.setattr(login.settings, "firebase_project_id", PROJECT_ID)
    monkeypatch.setattr(login.settings, "firebase_api_key", API_KEY)
    token_path = tmp_path / "token.json"

    target = login._resolve_login_target(
        EMAIL, token_path, login.TransportMode.COMBINED_WEBRTC_DRIVE, False
    )

    webrtc = WebRTCConfig(firebase_project_id=PROJECT_ID, firebase_api_key=API_KEY)
    drive = GdriveConnectionConfig(email=EMAIL, token_path=token_path)
    expected = ConnectionRouterConfig.combined_webrtc_drive(webrtc, drive)
    assert target.connection_router_config == expected

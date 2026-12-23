"""The transport mode of a login: the flags select one mode, and the
webrtc_with_drive mode puts WebRTC and Google Drive in one router config."""

import pytest

from syft.sync import login_flow
from syft.sync.login_flow import TransportMode, prepare_login_config
from syft.sync.connections.drive.drive_login import DriveLogin
from syft.sync.connections.webrtc.firebase.firebase_login import FirebaseLogin
from syft.sync.connections.config import ConnectionRouterConfig
from syft.sync.connections.drive.grdrive_config import GdriveConnectionConfig
from syft.sync.connections.webrtc.webrtc_config import WebRTCConfig

EMAIL = "do@example.com"
PROJECT_ID = "syft-test"
API_KEY = "test-api-key"


def test_login_with_no_mode_uses_drive():
    mode = login_flow._transport_mode(False, False, False)

    assert mode == TransportMode.DRIVE_ONLY


def test_login_with_two_modes_raises():
    with pytest.raises(ValueError, match="got webrtc_only, webrtc_with_drive"):
        login_flow._transport_mode(
            drive_only=False, webrtc_only=True, webrtc_with_drive=True
        )


def test_webrtc_with_drive_login_config_uses_both(tmp_path, monkeypatch):
    monkeypatch.setenv("SYFT_FIREBASE_PROJECT_ID", PROJECT_ID)
    monkeypatch.setenv("SYFT_FIREBASE_API_KEY", API_KEY)
    monkeypatch.delenv("SYFT_FIREBASE_EMULATOR_HOST", raising=False)
    token_path = tmp_path / "token.json"

    login_config = prepare_login_config(
        email=EMAIL, token_path=token_path, has_do_role=True, webrtc_with_drive=True
    )

    webrtc_config = WebRTCConfig(
        firebase_project_id=PROJECT_ID, firebase_api_key=API_KEY
    )
    drive_config = GdriveConnectionConfig(email=EMAIL, token_path=token_path)
    expected = ConnectionRouterConfig.webrtc_with_drive(webrtc_config, drive_config)
    assert login_config.manager_config.connection_router_config == expected


@pytest.mark.parametrize(
    ("mode_flag", "token_path", "login_types"),
    [
        ("drive_only", "token.json", [DriveLogin]),
        ("webrtc_only", None, [FirebaseLogin]),
        ("webrtc_with_drive", "token.json", [FirebaseLogin, DriveLogin]),
    ],
)
def test_transport_logins_match_mode(monkeypatch, mode_flag, token_path, login_types):
    monkeypatch.setenv("SYFT_FIREBASE_PROJECT_ID", PROJECT_ID)
    monkeypatch.setenv("SYFT_FIREBASE_API_KEY", API_KEY)
    monkeypatch.delenv("SYFT_FIREBASE_EMULATOR_HOST", raising=False)

    login_config = prepare_login_config(
        email=EMAIL, token_path=token_path, has_do_role=True, **{mode_flag: True}
    )

    assert [type(login) for login in login_config.transport_logins()] == login_types

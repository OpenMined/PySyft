"""Login with webrtc_only: the Firebase project comes from the settings, and no
Google login or Drive check runs."""

from pathlib import Path

import pytest

from syft.sync import login
from syft.sync.config.config import (
    OPENMINED_FIREBASE_API_KEY,
    OPENMINED_FIREBASE_PROJECT_ID,
)
from syft.sync.connections.config import ConnectionRouterConfig
from syft.sync.connections.webrtc.webrtc_config import WebRTCConfig
from syft.sync.syftbox_manager import SyftboxManagerConfig
from syft.sync.sync.collection_spec import CollectionSyncSpec

EMAIL = "do@example.com"
PROJECT_ID = "syft-test"
API_KEY = "test-api-key"
WEBRTC_ONLY = login.TransportMode.WEBRTC_ONLY


def test_webrtc_login_reads_firebase_settings(monkeypatch):
    monkeypatch.setenv("SYFT_FIREBASE_PROJECT_ID", PROJECT_ID)
    monkeypatch.setenv("SYFT_FIREBASE_API_KEY", API_KEY)
    monkeypatch.delenv("SYFT_FIREBASE_EMULATOR_HOST", raising=False)

    target = login._resolve_login_target(
        EMAIL, None, WEBRTC_ONLY, use_webrtc_turn_relay=False
    )

    webrtc_config = WebRTCConfig(
        firebase_project_id=PROJECT_ID, firebase_api_key=API_KEY
    )
    expected = ConnectionRouterConfig.one_connection(webrtc_config)
    assert target.connection_router_config == expected


def test_webrtc_login_reads_emulator_host_setting(monkeypatch):
    monkeypatch.setenv("SYFT_FIREBASE_PROJECT_ID", PROJECT_ID)
    monkeypatch.setenv("SYFT_FIREBASE_API_KEY", API_KEY)
    monkeypatch.setenv("SYFT_FIREBASE_EMULATOR_HOST", "127.0.0.1")

    target = login._resolve_login_target(
        EMAIL, None, WEBRTC_ONLY, use_webrtc_turn_relay=False
    )

    assert target.connection_router_config.p2p_con.firebase_emulator_host == (
        "127.0.0.1"
    )


def test_webrtc_login_runs_no_drive_version_check(monkeypatch):
    def read_drive(*args):
        raise AssertionError("A WebRTC login must not read Drive")

    monkeypatch.setattr(
        login, "handle_potential_version_mismatches_on_login", read_drive
    )
    webrtc_config = WebRTCConfig(
        firebase_project_id=PROJECT_ID, firebase_api_key=API_KEY
    )
    target = login.LoginTarget(
        EMAIL, ConnectionRouterConfig.one_connection(webrtc_config)
    )

    assert login._maybe_check_drive_versions(target) is False


def test_use_webrtc_turn_relay_turns_relay_on(monkeypatch):
    monkeypatch.setenv("SYFT_FIREBASE_PROJECT_ID", PROJECT_ID)
    monkeypatch.setenv("SYFT_FIREBASE_API_KEY", API_KEY)
    monkeypatch.delenv("SYFT_FIREBASE_EMULATOR_HOST", raising=False)

    target = login._resolve_login_target(
        EMAIL, None, WEBRTC_ONLY, use_webrtc_turn_relay=True
    )

    assert target.connection_router_config.p2p_con.use_turn_relay is True


def test_use_webrtc_turn_relay_with_drive_only_raises():
    with pytest.raises(
        ValueError, match="use_webrtc_turn_relay=True needs webrtc_only"
    ):
        login._resolve_login_target(
            EMAIL, None, login.TransportMode.DRIVE_ONLY, use_webrtc_turn_relay=True
        )


def test_webrtc_login_uses_openmined_project_by_default(monkeypatch):
    monkeypatch.delenv("SYFT_FIREBASE_PROJECT_ID", raising=False)
    monkeypatch.delenv("SYFT_FIREBASE_API_KEY", raising=False)
    monkeypatch.delenv("SYFT_FIREBASE_EMULATOR_HOST", raising=False)

    target = login._resolve_login_target(
        EMAIL, None, WEBRTC_ONLY, use_webrtc_turn_relay=False
    )

    webrtc_config = target.connection_router_config.p2p_con
    assert webrtc_config.firebase_project_id == OPENMINED_FIREBASE_PROJECT_ID
    assert webrtc_config.firebase_api_key == OPENMINED_FIREBASE_API_KEY


def test_webrtc_login_with_token_path_raises(monkeypatch):
    monkeypatch.setenv("SYFT_FIREBASE_PROJECT_ID", PROJECT_ID)
    monkeypatch.setenv("SYFT_FIREBASE_API_KEY", API_KEY)
    monkeypatch.delenv("SYFT_FIREBASE_EMULATOR_HOST", raising=False)

    with pytest.raises(ValueError, match="token_path"):
        login._resolve_login_target(
            EMAIL, "token.json", WEBRTC_ONLY, use_webrtc_turn_relay=False
        )


def test_webrtc_only_config_with_collection_specs_raises():
    spec = CollectionSyncSpec.public("syft_datasets", Path("datasets"))
    webrtc_config = WebRTCConfig(
        firebase_project_id=PROJECT_ID, firebase_api_key=API_KEY
    )
    webrtc_router_config = ConnectionRouterConfig.one_connection(webrtc_config)

    with pytest.raises(ValueError, match="Datasets do not go over WebRTC"):
        SyftboxManagerConfig.for_jupyter(
            EMAIL, webrtc_router_config, has_ds_role=True, collection_specs=[spec]
        )

"""Login with webrtc_only: the Firebase project comes from the settings, and no
Google login or Drive check runs."""

from pathlib import Path

import pytest

from syft.sync import login_flow, login
from syft.sync.login_flow import prepare_login_config
from syft.sync.config.config import (
    OPENMINED_FIREBASE_API_KEY,
    OPENMINED_FIREBASE_PROJECT_ID,
)
from syft.sync.connections.drive import drive_login
from syft.sync.connections.config import ConnectionRouterConfig
from syft.sync.connections.webrtc.webrtc_config import WebRTCConfig
from syft.sync.environments.environment import Environment
from syft.sync.sync.collection_spec import CollectionSyncSpec
from syft.sync.syftbox_manager import SyftboxManagerConfig

EMAIL = "do@example.com"
PROJECT_ID = "syft-test"
API_KEY = "test-api-key"


@pytest.fixture
def firebase_settings(monkeypatch):
    """The Firebase project of a WebRTC login, in the settings."""
    monkeypatch.setenv("SYFT_FIREBASE_PROJECT_ID", PROJECT_ID)
    monkeypatch.setenv("SYFT_FIREBASE_API_KEY", API_KEY)
    monkeypatch.delenv("SYFT_FIREBASE_EMULATOR_HOST", raising=False)


def prepare_webrtc_only_login_config(**kwargs) -> login_flow.LoginConfig:
    return prepare_login_config(
        email=EMAIL, has_do_role=True, webrtc_only=True, **kwargs
    )


def test_webrtc_login_reads_firebase_settings(firebase_settings):
    login_config = prepare_webrtc_only_login_config()

    webrtc_config = WebRTCConfig(
        firebase_project_id=PROJECT_ID, firebase_api_key=API_KEY
    )
    expected = ConnectionRouterConfig.one_connection(webrtc_config)
    assert login_config.manager_config.connection_router_config == expected


def test_webrtc_login_reads_emulator_host_setting(firebase_settings, monkeypatch):
    monkeypatch.setenv("SYFT_FIREBASE_EMULATOR_HOST", "127.0.0.1")

    login_config = prepare_webrtc_only_login_config()

    router_config = login_config.manager_config.connection_router_config
    assert router_config.p2p_con.firebase_emulator_host == "127.0.0.1"


def test_webrtc_login_runs_no_drive_version_check(firebase_settings, monkeypatch):
    def read_drive(*args):
        raise AssertionError("A WebRTC login must not read Drive")

    monkeypatch.setattr(
        drive_login, "handle_potential_version_mismatches_on_login", read_drive
    )
    login_config = prepare_webrtc_only_login_config()

    assert login_config.peering_login().handle_version_mismatches() is False


def test_webrtc_only_login_on_colab_asks_google_nothing(monkeypatch):
    def ask_google():
        raise AssertionError("A webrtc_only login must not sign in to Google")

    monkeypatch.setattr(login, "check_env", lambda: Environment.COLAB)
    monkeypatch.setattr(login, "get_email_colab", ask_google)

    assert login._maybe_fetch_colab_email(None, webrtc_only=True) is None


def test_use_webrtc_turn_relay_turns_relay_on(firebase_settings):
    login_config = prepare_webrtc_only_login_config(use_webrtc_turn_relay=True)

    router_config = login_config.manager_config.connection_router_config
    assert router_config.p2p_con.use_turn_relay is True


def test_use_webrtc_turn_relay_with_drive_only_raises():
    with pytest.raises(
        ValueError, match="use_webrtc_turn_relay=True needs webrtc_only"
    ):
        prepare_login_config(
            email=EMAIL,
            has_do_role=True,
            drive_only=True,
            use_webrtc_turn_relay=True,
        )


def test_webrtc_login_uses_openmined_project_by_default(monkeypatch):
    monkeypatch.delenv("SYFT_FIREBASE_PROJECT_ID", raising=False)
    monkeypatch.delenv("SYFT_FIREBASE_API_KEY", raising=False)
    monkeypatch.delenv("SYFT_FIREBASE_EMULATOR_HOST", raising=False)

    login_config = prepare_webrtc_only_login_config()

    webrtc_config = login_config.manager_config.connection_router_config.p2p_con
    assert webrtc_config.firebase_project_id == OPENMINED_FIREBASE_PROJECT_ID
    assert webrtc_config.firebase_api_key == OPENMINED_FIREBASE_API_KEY


def test_webrtc_login_with_token_path_raises(firebase_settings):
    with pytest.raises(ValueError, match="token_path"):
        prepare_webrtc_only_login_config(token_path="token.json")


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

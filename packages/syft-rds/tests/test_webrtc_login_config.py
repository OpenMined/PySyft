"""The syft-rds config of a WebRTC login."""

from pathlib import Path
from unittest.mock import MagicMock

import pytest
from syft_rds import login as rds_login
from syft_rds.config import DATASET_COLLECTION_SPECS

from syft.sync import login_flow
from syft.sync.login_flow import prepare_login_config
from syft.sync.connections.drive.drive_login import DriveLogin
from syft.sync.connections.webrtc.firebase.firebase_login import FirebaseLogin
from syft.sync.connections.config import ConnectionRouterConfig
from syft.sync.connections.webrtc.webrtc_config import WebRTCConfig
from syft.sync.environments.environment import Environment

EMAIL = "ds@example.com"
PROJECT_ID = "syft-test"
API_KEY = "test-api-key"


@pytest.fixture
def firebase_settings(monkeypatch):
    """The Firebase project of a WebRTC login, in the settings."""
    monkeypatch.setenv("SYFT_FIREBASE_PROJECT_ID", PROJECT_ID)
    monkeypatch.setenv("SYFT_FIREBASE_API_KEY", API_KEY)
    monkeypatch.delenv("SYFT_FIREBASE_EMULATOR_HOST", raising=False)


def test_webrtc_only_login_registers_no_dataset_specs(firebase_settings):
    # A dataset spec would make a DS sync delete its local dataset copies.
    login_config = prepare_login_config(
        email=EMAIL,
        has_ds_role=True,
        webrtc_only=True,
        collection_specs=DATASET_COLLECTION_SPECS,
    )

    config = login_config.manager_config
    watcher_config = config.datasite_watcher_syncer_config.datasite_watcher_cache_config
    assert watcher_config.collection_specs == []
    assert config.datasite_owner_syncer_config.collection_specs == []


def test_webrtc_with_drive_login_keeps_dataset_specs(firebase_settings, tmp_path):
    login_config = prepare_login_config(
        email=EMAIL,
        token_path=tmp_path / "token.json",
        has_ds_role=True,
        webrtc_with_drive=True,
        collection_specs=DATASET_COLLECTION_SPECS,
    )

    config = login_config.manager_config
    watcher_config = config.datasite_watcher_syncer_config.datasite_watcher_cache_config
    assert watcher_config.collection_specs == DATASET_COLLECTION_SPECS


@pytest.mark.parametrize("login", [rds_login.login_do, rds_login.login_ds])
def test_login_passes_webrtc_mode_and_relay_to_config(
    tmp_path, monkeypatch, firebase_settings, login
):
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "home")
    monkeypatch.setattr(login_flow, "check_env", lambda: Environment.JUPYTER)
    signed_in_logins = []
    for login_class in (DriveLogin, FirebaseLogin):
        monkeypatch.setattr(
            login_class, "sign_in", lambda login: signed_in_logins.append(login)
        )
    manager_configs = []
    monkeypatch.setattr(
        login_flow.SyftboxManager,
        "from_config",
        classmethod(lambda cls, config: manager_configs.append(config) or MagicMock()),
    )
    monkeypatch.setattr(login_flow, "_init_client_login", lambda *a, **kw: None)
    monkeypatch.setattr(
        rds_login.SyftRDSClient,
        "from_sync_engine",
        classmethod(lambda cls, sync_engine: MagicMock()),
    )

    login(
        EMAIL,
        token_path=tmp_path / "token.json",
        webrtc_with_drive=True,
        use_webrtc_turn_relay=True,
    )

    router_config = manager_configs[0].connection_router_config
    webrtc_config = WebRTCConfig(
        firebase_project_id=PROJECT_ID, firebase_api_key=API_KEY, use_turn_relay=True
    )
    assert router_config == ConnectionRouterConfig.webrtc_with_drive(
        webrtc_config, router_config.owner_store_con
    )
    assert router_config.owner_store_con.email == EMAIL
    signed_in_accounts = [(type(login), login.email) for login in signed_in_logins]
    assert signed_in_accounts == [
        (FirebaseLogin, EMAIL),
        (DriveLogin, EMAIL),
    ]

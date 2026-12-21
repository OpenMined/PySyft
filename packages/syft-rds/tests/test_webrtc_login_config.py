"""The syft-rds config of a WebRTC login."""

from pathlib import Path
from unittest.mock import MagicMock

import pytest
from syft_rds import login as rds_login
from syft_rds.config import DATASET_COLLECTION_SPECS, SyftRDSClientConfig

from syft.sync import client_setup
from syft.sync.connections.drive.drive_login import DriveLogin
from syft.sync.connections.webrtc.firebase.firebase_login import FirebaseLogin
from syft.sync.connections.config import ConnectionRouterConfig
from syft.sync.connections.drive.grdrive_config import GdriveConnectionConfig
from syft.sync.connections.webrtc.webrtc_config import WebRTCConfig
from syft.sync.environments.environment import Environment

EMAIL = "ds@example.com"
PROJECT_ID = "syft-test"
API_KEY = "test-api-key"


def test_webrtc_only_config_registers_no_dataset_specs():
    # A dataset spec would make a DS sync delete its local dataset copies.
    webrtc_config = WebRTCConfig(firebase_project_id="syft-test", firebase_api_key="k")
    webrtc_router_config = ConnectionRouterConfig.one_connection(webrtc_config)

    config = SyftRDSClientConfig.for_jupyter(
        "ds@example.com", webrtc_router_config, has_ds_role=True
    )

    sync = config.sync
    watcher_config = sync.datasite_watcher_syncer_config.datasite_watcher_cache_config
    assert watcher_config.collection_specs == []
    assert sync.datasite_owner_syncer_config.collection_specs == []


def test_webrtc_with_drive_config_keeps_dataset_specs():
    webrtc_config = WebRTCConfig(
        firebase_project_id=PROJECT_ID, firebase_api_key=API_KEY
    )
    drive_config = GdriveConnectionConfig(email=EMAIL)
    router_config = ConnectionRouterConfig.webrtc_with_drive(
        webrtc_config, drive_config
    )

    config = SyftRDSClientConfig.for_jupyter(EMAIL, router_config, has_ds_role=True)

    watcher_config = (
        config.sync.datasite_watcher_syncer_config.datasite_watcher_cache_config
    )
    assert watcher_config.collection_specs == DATASET_COLLECTION_SPECS


@pytest.mark.parametrize("login", [rds_login.login_do, rds_login.login_ds])
def test_login_passes_webrtc_mode_and_relay_to_config(tmp_path, monkeypatch, login):
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "home")
    for module in (rds_login, client_setup):
        monkeypatch.setattr(module, "check_env", lambda: Environment.JUPYTER)
    monkeypatch.setenv("SYFT_FIREBASE_PROJECT_ID", PROJECT_ID)
    monkeypatch.setenv("SYFT_FIREBASE_API_KEY", API_KEY)
    monkeypatch.delenv("SYFT_FIREBASE_EMULATOR_HOST", raising=False)
    signed_in_logins = []
    for login_class in (DriveLogin, FirebaseLogin):
        monkeypatch.setattr(
            login_class, "sign_in", lambda login: signed_in_logins.append(login)
        )
    monkeypatch.setattr(rds_login, "_init_client_login", lambda *a, **kw: None)
    configs = []
    monkeypatch.setattr(
        rds_login.SyftRDSClient,
        "from_config",
        classmethod(lambda cls, config: configs.append(config) or MagicMock()),
    )

    login(
        EMAIL,
        token_path=tmp_path / "token.json",
        webrtc_with_drive=True,
        use_webrtc_turn_relay=True,
    )

    router_config = configs[0].sync.connection_router_config
    webrtc_config = WebRTCConfig(
        firebase_project_id=PROJECT_ID, firebase_api_key=API_KEY, use_turn_relay=True
    )
    assert router_config == ConnectionRouterConfig.webrtc_with_drive(
        webrtc_config, router_config.owner_store_con
    )
    assert router_config.owner_store_con.email == EMAIL
    signed_in = [(type(login), login.email) for login in signed_in_logins]
    assert signed_in == [
        (FirebaseLogin, EMAIL),
        (DriveLogin, EMAIL),
    ]

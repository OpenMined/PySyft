"""The syft-rds config of a WebRTC login."""

from pathlib import Path
from unittest.mock import MagicMock

import pytest
from syft_rds import login as rds_login
from syft_rds.config import DATASET_COLLECTION_SPECS, SyftRDSClientConfig

import syft.sync.login
from syft.sync.connections.config import ConnectionRouterConfig
from syft.sync.connections.drive.grdrive_config import GdriveConnectionConfig
from syft.sync.connections.webrtc.webrtc_config import WebRTCConfig
from syft.sync.environments.environment import Environment

EMAIL = "ds@example.com"
PROJECT_ID = "syft-test"
API_KEY = "test-api-key"


def test_webrtc_config_registers_no_dataset_specs():
    # A dataset spec would make a DS sync delete its local dataset copies.
    webrtc = WebRTCConfig(firebase_project_id="syft-test", firebase_api_key="k")
    webrtc_router = ConnectionRouterConfig.one_connection(webrtc)

    config = SyftRDSClientConfig.for_jupyter(
        "ds@example.com", webrtc_router, has_ds_role=True
    )

    sync = config.sync
    watcher_config = sync.datasite_watcher_syncer_config.datasite_watcher_cache_config
    assert watcher_config.collection_specs == []
    assert sync.datasite_owner_syncer_config.collection_specs == []


def test_webrtc_with_drive_config_keeps_dataset_specs():
    webrtc = WebRTCConfig(firebase_project_id=PROJECT_ID, firebase_api_key=API_KEY)
    drive = GdriveConnectionConfig(email=EMAIL)
    router = ConnectionRouterConfig.webrtc_with_drive(webrtc, drive)

    config = SyftRDSClientConfig.for_jupyter(EMAIL, router, has_ds_role=True)

    watcher_config = (
        config.sync.datasite_watcher_syncer_config.datasite_watcher_cache_config
    )
    assert watcher_config.collection_specs == DATASET_COLLECTION_SPECS


@pytest.mark.parametrize("login", [rds_login.login_do, rds_login.login_ds])
def test_login_passes_webrtc_mode_and_relay_to_config(tmp_path, monkeypatch, login):
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "home")
    for module in (rds_login, syft.sync.login):
        monkeypatch.setattr(module, "check_env", lambda: Environment.JUPYTER)
    monkeypatch.setattr(syft.sync.login.settings, "firebase_project_id", PROJECT_ID)
    monkeypatch.setattr(syft.sync.login.settings, "firebase_api_key", API_KEY)
    monkeypatch.setattr(syft.sync.login.settings, "firebase_emulator_host", None)
    signed_in_emails = []
    monkeypatch.setattr(
        rds_login,
        "_maybe_sign_in_to_firebase",
        lambda target, syftbox_folder: signed_in_emails.append(target.email),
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

    router = configs[0].sync.connection_router_config
    webrtc = WebRTCConfig(
        firebase_project_id=PROJECT_ID, firebase_api_key=API_KEY, turn_relay=True
    )
    assert router == ConnectionRouterConfig.webrtc_with_drive(
        webrtc, router.owner_store_con
    )
    assert router.owner_store_con.email == EMAIL
    assert signed_in_emails == [EMAIL]

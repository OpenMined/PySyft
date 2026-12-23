from pathlib import Path
from unittest.mock import MagicMock

import pytest
from syft_rds import login as rds_login

from syft.sync import login_flow
from syft.sync.connections.drive.drive_login import DriveLogin
from syft.sync.environments.environment import Environment
from syft.sync.peers.peer_store import PeerStore

EMAIL = "do@openmined.org"


@pytest.mark.parametrize("login", [rds_login.login_do, rds_login.login_ds])
def test_login_restores_uploaded_key_file(tmp_path, monkeypatch, login):
    uploaded = tmp_path / "upload" / "crypto_keys.json"
    earlier = PeerStore.create(email=EMAIL, keys_path=uploaded)

    monkeypatch.setattr(Path, "home", lambda: tmp_path / "home")
    monkeypatch.setattr(login_flow, "check_env", lambda: Environment.JUPYTER)
    monkeypatch.setattr(DriveLogin, "sign_in", lambda login: None)
    monkeypatch.setattr(DriveLogin, "handle_version_mismatches", lambda login: False)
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

    login(EMAIL, token_path=tmp_path / "token.json", key_file=uploaded)

    keys_path = manager_configs[0].peer_manager_config.crypto_keys_path
    restored = PeerStore.create(email=EMAIL, keys_path=keys_path)
    assert restored.get_public_bundle() == earlier.get_public_bundle()

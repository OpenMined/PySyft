from pathlib import Path
from unittest.mock import MagicMock

from syft_enclaves import login as enclave_login
from syft_enclaves.enclave_job_client import EnclaveJobClient

from syft.sync import login_flow
from syft.sync.connections.drive.drive_cached_client import DriveCachedClient
from syft.sync.connections.drive.drive_login import DriveLogin
from syft.sync.connections.drive.mock_drive_service import (
    MockDriveBackingStore,
    MockDriveService,
)
from syft.sync.environments.environment import Environment
from syft.sync.peers.peer_store import PeerStore

EMAIL = "do@openmined.org"


def test_login_restores_uploaded_key_file(tmp_path, monkeypatch):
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
        enclave_login.SyftEnclaveClient,
        "from_sync_engine",
        classmethod(lambda cls, sync_engine: MagicMock()),
    )

    enclave_login.login_do(EMAIL, token_path=tmp_path / "token.json", key_file=uploaded)

    keys_path = manager_configs[0].peer_manager_config.crypto_keys_path
    restored = PeerStore.create(email=EMAIL, keys_path=keys_path)
    assert restored.get_public_bundle() == earlier.get_public_bundle()


def test_enclave_login_on_mock_drive_wraps_job_client(tmp_path, monkeypatch):
    backing_store = MockDriveBackingStore()

    def from_token_path(email, token_path):
        return DriveCachedClient.from_service(
            email, MockDriveService(backing_store, email)
        )

    monkeypatch.setattr(DriveCachedClient, "from_token_path", from_token_path)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)

    client = enclave_login.login_do(EMAIL, token_path=tmp_path / "token.json")

    assert isinstance(client._rds.job_client, EnclaveJobClient)

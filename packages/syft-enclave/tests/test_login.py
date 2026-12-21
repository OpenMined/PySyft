from pathlib import Path
from unittest.mock import MagicMock

from syft_enclaves import login as enclave_login

from syft.sync import client_setup
from syft.sync.connections.drive.drive_login import DriveLogin
from syft.sync.environments.environment import Environment
from syft.sync.peers.peer_store import PeerStore

EMAIL = "do@openmined.org"


def test_login_restores_uploaded_key_file(tmp_path, monkeypatch):
    uploaded = tmp_path / "upload" / "crypto_keys.json"
    earlier = PeerStore.create(email=EMAIL, keys_path=uploaded)

    monkeypatch.setattr(Path, "home", lambda: tmp_path / "home")
    for module in (enclave_login, client_setup):
        monkeypatch.setattr(module, "check_env", lambda: Environment.JUPYTER)
    monkeypatch.setattr(DriveLogin, "sign_in", lambda login: None)
    monkeypatch.setattr(DriveLogin, "check_versions", lambda login: False)
    monkeypatch.setattr(enclave_login, "_init_client_login", lambda *a, **kw: None)
    configs = []
    monkeypatch.setattr(
        enclave_login.SyftEnclaveClient,
        "from_config",
        classmethod(lambda cls, config: configs.append(config) or MagicMock()),
    )

    enclave_login.login_do(EMAIL, token_path=tmp_path / "token.json", key_file=uploaded)

    keys_path = configs[0].sync.peer_manager_config.crypto_keys_path
    restored = PeerStore.create(email=EMAIL, keys_path=keys_path)
    assert restored.get_public_bundle() == earlier.get_public_bundle()

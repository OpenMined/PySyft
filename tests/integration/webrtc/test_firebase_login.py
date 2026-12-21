"""The sign-in of a WebRTC login on the Firebase emulators: the first login on
a machine asks for the emailed link, and the next one asks nothing."""

from pathlib import Path

import pytest

from syft.sync import login
from syft.sync.connections.config import ConnectionRouterConfig
from syft.sync.connections.webrtc.firebase.auth import (
    FirebaseSession,
    load_refresh_token,
)
from syft.sync.syftbox_manager import SyftboxManagerConfig
from tests.integration.webrtc.firebase_emulators import (
    EMULATOR_CONFIG,
    EMULATOR_PROJECT,
    PROJECT_ID,
    clear_emulators,
    fetch_emailed_link,
)

EMAIL = "do@example.com"

pytestmark = pytest.mark.usefixtures("firebase_emulators")


@pytest.fixture
def manager_config(tmp_path, monkeypatch) -> SyftboxManagerConfig:
    """The config of a webrtc_only login, with its syftbox in ``tmp_path``."""
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    router_config = ConnectionRouterConfig.one_connection(EMULATOR_CONFIG)
    return SyftboxManagerConfig.for_jupyter(EMAIL, router_config, has_do_role=True)


@pytest.fixture
def asked_emails(monkeypatch) -> list[str]:
    """The emails that login asked a sign-in link for."""
    asked_emails: list[str] = []

    def ask_sign_in_link(email: str) -> str:
        asked_emails.append(email)
        return fetch_emailed_link(email)

    monkeypatch.setattr(login, "_ask_sign_in_link", ask_sign_in_link)
    return asked_emails


def test_second_login_on_machine_asks_no_link(manager_config, asked_emails):
    login._maybe_sign_in_to_firebase(manager_config)
    login._maybe_sign_in_to_firebase(manager_config)

    assert asked_emails == [EMAIL]
    syftbox_folder = manager_config.syftbox_folder
    session_path = login.firebase_session_path(syftbox_folder, PROJECT_ID)
    refresh_token = load_refresh_token(session_path)
    assert FirebaseSession(EMULATOR_PROJECT, session_path, refresh_token).id_token()


def test_refused_session_asks_for_new_link(manager_config, asked_emails):
    login._maybe_sign_in_to_firebase(manager_config)
    # Firebase refuses the saved session of a user that no longer exists.
    clear_emulators()

    login._maybe_sign_in_to_firebase(manager_config)

    assert asked_emails == [EMAIL, EMAIL]

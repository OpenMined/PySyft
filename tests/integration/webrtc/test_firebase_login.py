"""The sign-in of a WebRTC login on the Firebase emulators: the first login on
a machine asks for the emailed link, and the next one asks nothing."""

import pytest

from syft.sync.connections.webrtc.firebase.auth import (
    FirebaseSession,
    firebase_session_path,
    load_refresh_token,
)
from syft.sync.connections.webrtc.firebase.firebase_login import FirebaseLogin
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
def firebase_login(tmp_path) -> FirebaseLogin:
    """The Firebase login of a client whose syftbox is ``tmp_path``."""
    return FirebaseLogin(EMAIL, EMULATOR_CONFIG, tmp_path)


@pytest.fixture
def asked_emails(monkeypatch) -> list[str]:
    """The emails that login asked a sign-in link for."""
    asked_emails: list[str] = []

    def ask_sign_in_link(email: str) -> str:
        asked_emails.append(email)
        return fetch_emailed_link(email)

    monkeypatch.setattr(
        "syft.sync.connections.webrtc.firebase.firebase_login._ask_sign_in_link",
        ask_sign_in_link,
    )
    return asked_emails


def test_second_login_on_machine_asks_no_link(firebase_login, asked_emails):
    firebase_login.sign_in()
    firebase_login.sign_in()

    assert asked_emails == [EMAIL]
    session_path = firebase_session_path(firebase_login.syftbox_folder, PROJECT_ID)
    refresh_token = load_refresh_token(session_path)
    assert FirebaseSession(EMULATOR_PROJECT, session_path, refresh_token).id_token()


def test_refused_session_asks_for_new_link(firebase_login, asked_emails):
    firebase_login.sign_in()
    # Firebase refuses the saved session of a user that no longer exists.
    clear_emulators()

    firebase_login.sign_in()

    assert asked_emails == [EMAIL, EMAIL]

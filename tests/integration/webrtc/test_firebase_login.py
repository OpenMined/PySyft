"""The Google sign-in of a WebRTC login on the Firebase emulators: the first
login on a machine asks for a Google consent, and the next one asks nothing
while its sign-in still works."""

import jwt
import pytest

from syft.sync import login
from syft.sync.connections.webrtc.firebase import key_attestation
from syft.sync.connections.webrtc.firebase.auth import (
    ConsentAnswer,
    FirebaseSession,
    firebase_session_path,
    key_attestation_path,
    load_key_attestation,
    load_refresh_token,
)
from syft.sync.connections.webrtc.firebase.project import FirebaseProject
from syft.sync.peers.peer_store import datasite_crypto_keys_path
from tests.integration.webrtc.firebase_emulators import (
    EMULATOR_CONFIG,
    EMULATOR_PROJECT,
    GOOGLE,
    PROJECT_ID,
    clear_emulators,
    google_consent,
)

EMAIL = "do@example.com"
OTHER = "other@example.com"
TARGET = login.LoginTarget(EMAIL, None, False, EMULATOR_CONFIG)

pytestmark = pytest.mark.usefixtures("firebase_emulators")


@pytest.fixture
def asked(monkeypatch) -> list[str]:
    """The emails that login asked a Google consent for."""
    asked: list[str] = []

    def ask_google_consent(
        project: FirebaseProject, email: str, nonce: str
    ) -> ConsentAnswer:
        asked.append(email)
        return google_consent(email, nonce)

    monkeypatch.setattr(login, "_ask_google_consent", ask_google_consent)
    return asked


def test_second_login_on_machine_asks_no_consent(tmp_path, asked):
    login._maybe_sign_in_to_firebase(TARGET, tmp_path)
    login._maybe_sign_in_to_firebase(TARGET, tmp_path)

    assert asked == [EMAIL]
    session_path = firebase_session_path(tmp_path, PROJECT_ID)
    refresh_token = load_refresh_token(session_path)
    assert FirebaseSession(EMULATOR_PROJECT, session_path, refresh_token).id_token()


def test_refused_session_asks_for_new_consent(tmp_path, asked):
    login._maybe_sign_in_to_firebase(TARGET, tmp_path)
    # Firebase refuses the saved session of a user that no longer exists.
    clear_emulators()

    login._maybe_sign_in_to_firebase(TARGET, tmp_path)

    assert asked == [EMAIL, EMAIL]


def test_new_keys_ask_for_new_consent(tmp_path, asked):
    login._maybe_sign_in_to_firebase(TARGET, tmp_path)
    # The next login creates other keys.
    datasite_crypto_keys_path(tmp_path, EMAIL).unlink()

    login._maybe_sign_in_to_firebase(TARGET, tmp_path)

    assert asked == [EMAIL, EMAIL]


def test_retired_google_key_asks_for_new_consent(tmp_path, asked, monkeypatch):
    login._maybe_sign_in_to_firebase(TARGET, tmp_path)
    attestation_path = key_attestation_path(tmp_path, PROJECT_ID)
    first_pk_token = load_key_attestation(attestation_path).pk_token

    def retire_first_key(pk_token: str) -> object:
        if pk_token == first_pk_token:
            raise jwt.PyJWKClientError("Unable to find a signing key")
        return GOOGLE.signing_key(pk_token)

    monkeypatch.setattr(key_attestation, "google_signing_key", retire_first_key)
    login._maybe_sign_in_to_firebase(TARGET, tmp_path)

    assert asked == [EMAIL, EMAIL]
    assert load_key_attestation(attestation_path).pk_token != first_pk_token


def test_consent_of_other_google_account_raises(tmp_path, monkeypatch):
    def consent_of_other(
        project: FirebaseProject, email: str, nonce: str
    ) -> ConsentAnswer:
        return google_consent(OTHER, nonce)

    monkeypatch.setattr(login, "_ask_google_consent", consent_of_other)

    with pytest.raises(ValueError, match=f"got {OTHER}"):
        login._maybe_sign_in_to_firebase(TARGET, tmp_path)

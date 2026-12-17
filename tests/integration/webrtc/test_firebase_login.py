"""The Google sign-in of a WebRTC login on the Firebase emulators: the first
login on a machine asks for a Google consent, and the next one asks nothing
while its sign-in still works."""

import jwt
import pytest

from syft.sync import login
from syft.sync.connections.webrtc.firebase import key_bundle_proof
from syft.sync.connections.webrtc.firebase.auth import (
    FirebaseSession,
    GoogleConsentRequest,
    firebase_session_path,
    key_bundle_proof_path,
    load_key_bundle_proof,
    load_refresh_token,
)
from syft.sync.peers.peer_store import datasite_crypto_keys_path
from tests.integration.webrtc.firebase_emulators import (
    EMULATOR_CONFIG,
    EMULATOR_PROJECT,
    FAKE_GOOGLE,
    PROJECT_ID,
    answer_consent_with_fake_google,
    build_fake_google_redirect_url,
    clear_emulators,
    create_emulator_consent_request,
)

EMAIL = "do@example.com"
OTHER = "other@example.com"
TARGET = login.LoginTarget(EMAIL, None, False, EMULATOR_CONFIG)

pytestmark = pytest.mark.usefixtures(
    "firebase_emulators", "consent_request_without_firebase"
)


@pytest.fixture
def consent_request_without_firebase(monkeypatch) -> None:
    """Make login create consent requests that the Auth emulator accepts."""
    monkeypatch.setattr(
        login, "create_google_consent_request", create_emulator_consent_request
    )


@pytest.fixture
def asked_emails(monkeypatch) -> list[str]:
    """The emails that login asked a Google consent for."""
    asked_emails: list[str] = []

    def ask_google_consent(consent_request: GoogleConsentRequest) -> str:
        asked_emails.append(consent_request.email)
        return answer_consent_with_fake_google(consent_request)

    monkeypatch.setattr(login, "_ask_google_consent", ask_google_consent)
    return asked_emails


def test_second_login_on_machine_asks_no_consent(tmp_path, asked_emails):
    login._maybe_sign_in_to_firebase(TARGET, tmp_path)
    login._maybe_sign_in_to_firebase(TARGET, tmp_path)

    assert asked_emails == [EMAIL]
    session_path = firebase_session_path(tmp_path, PROJECT_ID)
    refresh_token = load_refresh_token(session_path)
    assert FirebaseSession(EMULATOR_PROJECT, session_path, refresh_token).id_token()


def test_refused_session_asks_for_new_consent(tmp_path, asked_emails):
    login._maybe_sign_in_to_firebase(TARGET, tmp_path)
    # Firebase refuses the saved session of a user that no longer exists.
    clear_emulators()

    login._maybe_sign_in_to_firebase(TARGET, tmp_path)

    assert asked_emails == [EMAIL, EMAIL]


def test_new_keys_ask_for_new_consent(tmp_path, asked_emails):
    login._maybe_sign_in_to_firebase(TARGET, tmp_path)
    # The next login creates other keys.
    datasite_crypto_keys_path(tmp_path, EMAIL).unlink()

    login._maybe_sign_in_to_firebase(TARGET, tmp_path)

    assert asked_emails == [EMAIL, EMAIL]


def test_retired_google_key_asks_for_new_consent(tmp_path, asked_emails, monkeypatch):
    login._maybe_sign_in_to_firebase(TARGET, tmp_path)
    proof_path = key_bundle_proof_path(tmp_path, PROJECT_ID)
    first_pk_token = load_key_bundle_proof(proof_path).pk_token

    def fetch_key_except_first_token(pk_token: str) -> object:
        if pk_token == first_pk_token:
            raise jwt.PyJWKClientError("Unable to find a signing key")
        return FAKE_GOOGLE.fetch_signing_key(pk_token)

    monkeypatch.setattr(
        key_bundle_proof, "fetch_google_signing_key", fetch_key_except_first_token
    )
    login._maybe_sign_in_to_firebase(TARGET, tmp_path)

    assert asked_emails == [EMAIL, EMAIL]
    assert load_key_bundle_proof(proof_path).pk_token != first_pk_token


def test_consent_of_other_google_account_raises(tmp_path, monkeypatch):
    def ask_consent_as_other(consent_request: GoogleConsentRequest) -> str:
        return build_fake_google_redirect_url(OTHER, consent_request)

    monkeypatch.setattr(login, "_ask_google_consent", ask_consent_as_other)

    with pytest.raises(ValueError, match=f"got {OTHER}"):
        login._maybe_sign_in_to_firebase(TARGET, tmp_path)

"""Firebase Auth for WebRTC mode: the sign-in with Google, and the ID tokens
that the Firebase REST APIs need.

One Google consent gives the Firebase session and the Google ID token whose
nonce commits to the key bundle of the client. Its pk_token, with a GQ
signature in place of Google's, is what the client keeps and publishes.
"""

import json
import os
import secrets
import threading
import time
from dataclasses import dataclass
from http import HTTPStatus
from pathlib import Path
from typing import Any

from syft.sync.connections.webrtc.firebase.key_bundle_proof import (
    KeyBundleProof,
    KeyBundleProofError,
    bundle_nonce,
    create_own_project_verifier,
    gq_sign_id_token,
)
from syft.sync.connections.webrtc.firebase.project import FirebaseProject
from syft.sync.connections.webrtc.firebase.rest import FirebaseRequestError, post_json
from syft.sync.sync.constants import CACHE_DIR

# One session file for each project, under the syftbox folder.
SESSIONS_PATH = Path(CACHE_DIR) / "webrtc" / "firebase_sessions"
# Only the user can read a session file or a key bundle proof file.
PRIVATE_FILE_MODE = 0o600
# A new ID token comes when the old one has less time than this left.
ID_TOKEN_MARGIN_SECONDS = 300
REFRESH_TOKEN_KEY = "refresh_token"
GOOGLE_PROVIDER_ID = "google.com"
# Google sends the browser here after the consent. The page does not load, and
# the user pastes its address.
CONSENT_REDIRECT_URI = "http://localhost"
GOOGLE_SCOPES = "openid email"
NONCE_RND_BYTES = 16


@dataclass(frozen=True)
class GoogleConsentRequest:
    """A request for the Google consent of a user, and the key bundle that the
    nonce of its ID token commits to."""

    # The Google consent page that the user opens.
    url: str
    # The Firebase sign-in that waits for the answer to the consent.
    session_id: str
    # The email whose Google account must give the consent.
    email: str
    bundle: dict[str, Any]
    nonce_rnd: str

    @property
    def nonce(self) -> str:
        """The nonce of the ID token, which commits to ``bundle``."""
        return bundle_nonce(self.bundle, self.nonce_rnd)


def firebase_session_path(syftbox_folder: Path, project_id: str) -> Path:
    """Return the path of the session file of ``project_id``."""
    return syftbox_folder / SESSIONS_PATH / f"{project_id}.json"


def key_bundle_proof_path(syftbox_folder: Path, project_id: str) -> Path:
    """Return the path of the proof of the key bundle in ``project_id``."""
    return syftbox_folder / SESSIONS_PATH / f"{project_id}.key_bundle_proof.json"


def create_google_consent_request(
    project: FirebaseProject, email: str, bundle: dict[str, Any]
) -> GoogleConsentRequest:
    """Return a request for the Google consent of ``email`` to sign in to
    ``project``. The nonce of the ID token that Google signs commits to
    ``bundle``."""
    nonce_rnd = secrets.token_hex(NONCE_RND_BYTES)
    reply = post_json(
        f"{project.auth_url}/accounts:createAuthUri?key={project.api_key}",
        {
            "providerId": GOOGLE_PROVIDER_ID,
            "continueUri": CONSENT_REDIRECT_URI,
            "authFlowType": "CODE_FLOW",
            "oauthScope": GOOGLE_SCOPES,
            # login_hint selects the Google account of the email on the page.
            "customParameter": {
                "nonce": bundle_nonce(bundle, nonce_rnd),
                "login_hint": email,
            },
        },
    )
    return GoogleConsentRequest(
        reply["authUri"], reply["sessionId"], email, bundle, nonce_rnd
    )


def sign_in_with_google(
    project: FirebaseProject,
    syftbox_folder: Path,
    consent_request: GoogleConsentRequest,
    redirect_url: str,
) -> str:
    """Sign in to ``project`` with the answer to ``consent_request``, save the
    session, and return the pk_token of the Google ID token.

    ``redirect_url`` is the address that Google sent the browser to after the
    consent.

    Raises:
        ValueError: The user signed in with the Google account of another
            email.
        KeyBundleProofError: Google did not sign the ID token.
        ConnectionError: Firebase refuses the sign-in, or Google's keys cannot
            be fetched.
    """
    reply = post_json(
        f"{project.auth_url}/accounts:signInWithIdp?key={project.api_key}",
        {
            "requestUri": redirect_url,
            "sessionId": consent_request.session_id,
            "returnSecureToken": True,
            "returnIdpCredential": True,
        },
    )
    email = consent_request.email
    if reply["email"].lower() != email.lower():
        raise ValueError(
            f"Expected a Google sign-in as {email}, got {reply['email']}. Log in "
            f"again, and sign in with the Google account of {email}."
        )
    session_path = firebase_session_path(syftbox_folder, project.project_id)
    save_refresh_token(session_path, reply["refreshToken"])
    return gq_sign_id_token(reply["oauthIdToken"])


def has_valid_session_and_key_bundle_proof(
    project: FirebaseProject, email: str, bundle: dict[str, Any], syftbox_folder: Path
) -> bool:
    """Return whether this machine has a session that Firebase accepts, and a
    key bundle proof that still proves that ``bundle`` belongs to ``email``.

    A key bundle proof stops proving the bundle when the keys change, or when
    Google no longer lists the key that signed its pk_token.

    Raises:
        ConnectionError: Firebase fails for another reason than a refused
            session, or Google's keys cannot be fetched.
    """
    session_path = firebase_session_path(syftbox_folder, project.project_id)
    proof_path = key_bundle_proof_path(syftbox_folder, project.project_id)
    has_files = session_path.exists() and proof_path.exists()
    if not has_files or session_is_refused(project, session_path):
        return False
    return proof_proves_keys(load_key_bundle_proof(proof_path), email, bundle)


def proof_proves_keys(
    proof: KeyBundleProof, email: str, bundle: dict[str, Any]
) -> bool:
    """Return whether ``proof`` proves that ``bundle`` belongs to ``email``.

    Raises:
        ConnectionError: Google's keys cannot be fetched.
    """
    if proof.bundle != bundle:
        return False
    try:
        create_own_project_verifier(proof).verify(email, proof.to_record())
    except KeyBundleProofError:
        return False
    return True


def save_key_bundle_proof(path: Path, proof: KeyBundleProof) -> None:
    """Write ``proof`` to ``path``, readable only by the user."""
    write_private_json(path, proof.to_record())


def load_key_bundle_proof(path: Path) -> KeyBundleProof:
    """Return the proof that ``save_key_bundle_proof`` saved.

    Raises:
        FileNotFoundError: No proof is saved in ``path``.
    """
    if not path.exists():
        raise FileNotFoundError(
            f"No key bundle proof in {path}. Log in with webrtc to sign in."
        )
    return KeyBundleProof.from_record(json.loads(path.read_text()))


def save_refresh_token(session_path: Path, refresh_token: str) -> None:
    write_private_json(session_path, {REFRESH_TOKEN_KEY: refresh_token})


def write_private_json(path: Path, data: dict[str, str]) -> None:
    """Write ``data`` to ``path`` in one step, readable only by the user."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_suffix(".tmp")
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC
    with os.fdopen(os.open(temp_path, flags, PRIVATE_FILE_MODE), "w") as file:
        json.dump(data, file)
    os.replace(temp_path, path)


def load_refresh_token(session_path: Path) -> str:
    """Return the refresh token that ``save_refresh_token`` saved.

    Raises:
        FileNotFoundError: No session is saved in ``session_path``.
    """
    if not session_path.exists():
        raise FileNotFoundError(
            f"No Firebase session in {session_path}. Log in with webrtc to sign in."
        )
    return json.loads(session_path.read_text())[REFRESH_TOKEN_KEY]


def session_is_refused(project: FirebaseProject, session_path: Path) -> bool:
    """Return whether Firebase refuses the session in ``session_path``, as it
    does when the user was deleted or disabled.

    Raises:
        ConnectionError: Firebase fails for another reason.
    """
    refresh_token = load_refresh_token(session_path)
    try:
        FirebaseSession(project, session_path, refresh_token).id_token()
    except FirebaseRequestError as err:
        if err.status == HTTPStatus.BAD_REQUEST:
            return True
        raise
    else:
        return False


class FirebaseSession:
    """The ID tokens of the user who signed in to a Firebase project. It works
    from any thread."""

    def __init__(
        self, project: FirebaseProject, session_path: Path, refresh_token: str
    ):
        """``session_path`` gets each new refresh token that Firebase gives."""
        self._project = project
        self._session_path = session_path
        self._refresh_token = refresh_token
        self._lock = threading.Lock()
        self._id_token = ""
        # In time.time() seconds: the wall clock runs on while the machine
        # sleeps, and the token expires on it too.
        self._id_token_expiry = 0.0

    def id_token(self) -> str:
        """Return an ID token that works for at least
        ``ID_TOKEN_MARGIN_SECONDS``.

        Raises:
            ConnectionError: Firebase refuses the saved session.
        """
        with self._lock:
            if time.time() > self._id_token_expiry - ID_TOKEN_MARGIN_SECONDS:
                self._refresh_id_token()
            return self._id_token

    def expire_id_token(self) -> None:
        """Make the next ``id_token`` call get a new token, as after Firebase
        said that the token expired."""
        with self._lock:
            self._id_token_expiry = 0.0

    def _refresh_id_token(self) -> None:
        reply = post_json(
            f"{self._project.token_url}/token?key={self._project.api_key}",
            {"grantType": "refresh_token", "refreshToken": self._refresh_token},
        )
        self._id_token = reply["id_token"]
        self._id_token_expiry = time.time() + int(reply["expires_in"])
        # Firebase can give a new refresh token in place of the old one.
        self._refresh_token = reply["refresh_token"]
        save_refresh_token(self._session_path, self._refresh_token)

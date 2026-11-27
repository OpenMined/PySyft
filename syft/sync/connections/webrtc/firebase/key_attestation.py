"""OpenPubkey key attestation for the key directory of WebRTC mode.

At sign-in, Google signs an ID token, the pk_token, whose nonce commits to the
key bundle of the client. The client signs the pk_token with the identity key
of the bundle. A peer checks both before it pins the bundle, so the admins of
the Firebase project cannot swap a bundle.
"""

import base64
import binascii
import hashlib
import json
import time
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import jwt
import syft_crypto_python as syc
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

from syft.sync.peers.exceptions import UnprovenKeyBundleError

GOOGLE_JWKS_URL = "https://www.googleapis.com/oauth2/v3/certs"
# Google writes iss with or without the scheme.
GOOGLE_ISSUERS = ["https://accounts.google.com", "accounts.google.com"]
PK_TOKEN_ALGORITHMS = ["RS256"]
REQUIRED_CLAIMS = ["iss", "aud", "exp", "email", "email_verified", "nonce"]
# Firebase signs a user in with a Google ID token until its exp; this margin
# covers the skew of their clocks.
FIREBASE_CLOCK_SKEW_SECONDS = 300
# The fields of a key record, at keys/{email} in the Realtime Database.
BUNDLE_FIELD = "bundle"
PK_TOKEN_FIELD = "pk_token"
NONCE_RND_FIELD = "nonce_rnd"
SIG_FIELD = "sig"
RECORD_FIELDS = (BUNDLE_FIELD, PK_TOKEN_FIELD, NONCE_RND_FIELD, SIG_FIELD)

# pk_token -> the public key that signed it
SigningKeyOf = Callable[[str], Any]

# Fetches Google's keys at the first use, and keeps them for a while.
_google_keys = jwt.PyJWKClient(GOOGLE_JWKS_URL)


def google_signing_key(pk_token: str) -> Any:
    """Return the key of Google that signed ``pk_token``.

    Raises:
        jwt.PyJWKClientError: Google lists no key with the kid of
            ``pk_token``, or cannot be reached.
    """
    return _google_keys.get_signing_key_from_jwt(pk_token).key


def own_project_attestor(attestation: "KeyAttestation") -> "GoogleOpenPubkeyAttestor":
    """Return the attestor of the project in which ``attestation`` was made:
    each pk_token must have the ``aud`` of its pk_token."""
    client_id = pk_token_claims(attestation.pk_token)["aud"]
    return GoogleOpenPubkeyAttestor(client_id, google_signing_key)


def pk_token_expired(pk_token: str) -> bool:
    """Return whether Firebase no longer signs anyone in with ``pk_token``."""
    expiry = pk_token_claims(pk_token)["exp"]
    return time.time() > expiry + FIREBASE_CLOCK_SKEW_SECONDS


def bundle_nonce(bundle: dict[str, Any], nonce_rnd: str) -> str:
    """Return the nonce that commits to ``bundle``: the SHA-256, in hex, of the
    canonical JSON of ``bundle`` and ``nonce_rnd``."""
    canonical = json.dumps(bundle, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(f"{canonical}{nonce_rnd}".encode()).hexdigest()


def pk_token_claims(pk_token: str) -> dict[str, Any]:
    """Return the claims of ``pk_token``, with no check of its signature."""
    return jwt.decode(pk_token, options={"verify_signature": False})


class KeyAttestationError(UnprovenKeyBundleError):
    """A key record fails a check. The message names the check."""


@dataclass(frozen=True)
class KeyAttestation:
    """The proof that the owner of an email published ``bundle``."""

    bundle: dict[str, Any]
    # The Google ID token whose nonce commits to the bundle.
    pk_token: str
    nonce_rnd: str
    # Base64url Ed25519 signature over the pk_token, by the identity key of
    # the bundle.
    sig: str

    @classmethod
    def signed(
        cls,
        bundle: dict[str, Any],
        pk_token: str,
        nonce_rnd: str,
        sign_with_identity_key: Callable[[bytes], bytes],
    ) -> "KeyAttestation":
        """Return the attestation of ``bundle``, with the signature of
        ``sign_with_identity_key`` over ``pk_token``."""
        signature = sign_with_identity_key(pk_token.encode())
        sig = base64.urlsafe_b64encode(signature).decode()
        return cls(bundle, pk_token, nonce_rnd, sig)

    @classmethod
    def from_record(cls, record: dict[str, str]) -> "KeyAttestation":
        """Return the attestation in ``record``, a key record.

        Raises:
            KeyAttestationError: ``record`` has other fields than
                ``RECORD_FIELDS``, or its bundle is not JSON.
        """
        if not isinstance(record, dict):
            raise KeyAttestationError(
                f"Expected a key record, an object with the fields "
                f"{RECORD_FIELDS}, got a {type(record).__name__}"
            )
        if sorted(record) != sorted(RECORD_FIELDS):
            raise KeyAttestationError(
                f"Expected a key record with the fields {RECORD_FIELDS}, got "
                f"{sorted(record)}"
            )
        try:
            bundle = json.loads(record[BUNDLE_FIELD])
        except json.JSONDecodeError as err:
            raise KeyAttestationError(f"The bundle is not JSON: {err}") from err
        return cls(
            bundle, record[PK_TOKEN_FIELD], record[NONCE_RND_FIELD], record[SIG_FIELD]
        )

    def record(self) -> dict[str, str]:
        """Return the key record that holds this attestation."""
        return {
            BUNDLE_FIELD: json.dumps(self.bundle),
            PK_TOKEN_FIELD: self.pk_token,
            NONCE_RND_FIELD: self.nonce_rnd,
            SIG_FIELD: self.sig,
        }


class KeyAttestor(ABC):
    """Proves that a key bundle belongs to an email."""

    @abstractmethod
    def attest(self, email: str, record: dict[str, str]) -> dict[str, Any]:
        """Return the bundle of ``record`` if it belongs to ``email``.

        Raises:
            KeyAttestationError: ``record`` fails a check.
        """


class GoogleOpenPubkeyAttestor(KeyAttestor):
    """Checks a key record with its pk_token, which Google signed.

    ``exp`` is ignored: a pk_token proves the bundle as long as Google lists
    the key that signed it.
    """

    def __init__(self, client_id: str, signing_key_of: SigningKeyOf):
        """``client_id`` is the Google OAuth client of the sign-in of the
        project, the ``aud`` of each pk_token."""
        self._client_id = client_id
        self._signing_key_of = signing_key_of

    def attest(self, email: str, record: dict[str, str]) -> dict[str, Any]:
        attestation = KeyAttestation.from_record(record)
        claims = self._verified_claims(attestation.pk_token)
        check_email(email, claims)
        check_nonce(attestation, claims)
        check_sig(attestation)
        return attestation.bundle

    def _verified_claims(self, pk_token: str) -> dict[str, Any]:
        """Return the claims of ``pk_token`` after the checks of its
        signature, ``iss``, ``aud`` and required claims.

        Raises:
            ConnectionError: Google's keys cannot be fetched.
            KeyAttestationError: the pk_token fails a check.
        """
        try:
            key = self._signing_key_of(pk_token)
        except jwt.PyJWKClientConnectionError as err:
            raise ConnectionError(f"Could not fetch Google's keys: {err}") from err
        except jwt.PyJWKClientError as err:
            raise KeyAttestationError(
                f"Google lists no key that signed the pk_token: {err}"
            ) from err
        except jwt.DecodeError as err:
            raise KeyAttestationError(f"The pk_token is not a JWT: {err}") from err
        try:
            return jwt.decode(
                pk_token,
                key,
                algorithms=PK_TOKEN_ALGORITHMS,
                audience=self._client_id,
                issuer=GOOGLE_ISSUERS,
                # The time claims do not matter, and Google's clock can run
                # ahead of the local one.
                options={
                    "verify_exp": False,
                    "verify_iat": False,
                    "require": REQUIRED_CLAIMS,
                },
            )
        except jwt.InvalidTokenError as err:
            raise KeyAttestationError(f"The pk_token fails a check: {err}") from err


def check_email(email: str, claims: dict[str, Any]) -> None:
    """Check that the pk_token is for ``email``, and that Google verified it.

    Raises:
        KeyAttestationError: the pk_token is for another email, or Google did
            not verify the email.
    """
    if claims["email"].lower() != email.lower():
        raise KeyAttestationError(
            f"Expected a pk_token for {email}, got one for {claims['email']}"
        )
    if claims["email_verified"] is not True:
        raise KeyAttestationError(f"Google did not verify the email {email}")


def check_nonce(attestation: KeyAttestation, claims: dict[str, Any]) -> None:
    """Check that the nonce of the pk_token commits to the bundle.

    Raises:
        KeyAttestationError: the nonce of the pk_token does not commit to the
            bundle.
    """
    expected = bundle_nonce(attestation.bundle, attestation.nonce_rnd)
    if claims["nonce"] != expected:
        raise KeyAttestationError(
            "The nonce of the pk_token does not commit to the bundle: expected "
            f"{expected}, got {claims['nonce']}"
        )


def check_sig(attestation: KeyAttestation) -> None:
    """Check that the identity key of the bundle signed the pk_token.

    Raises:
        KeyAttestationError: the sig over the pk_token is not by the identity
            key of the bundle.
    """
    try:
        identity_key = syc.SyftPublicKeyBundle.from_did_document(
            attestation.bundle
        ).identity_key_bytes
    except ValueError as err:
        raise KeyAttestationError(f"The bundle is not a key bundle: {err}") from err
    try:
        signature = base64.urlsafe_b64decode(attestation.sig)
    except binascii.Error as err:
        raise KeyAttestationError(f"The sig is not base64url: {err}") from err
    try:
        Ed25519PublicKey.from_public_bytes(bytes(identity_key)).verify(
            signature, attestation.pk_token.encode()
        )
    except InvalidSignature as err:
        raise KeyAttestationError(
            "The sig over the pk_token is not by the identity key of the bundle"
        ) from err

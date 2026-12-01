"""OpenPubkey key attestation for the key directory of WebRTC mode.

At sign-in, Google signs an ID token whose nonce commits to the key bundle of
the client. The client replaces Google's RSA signature with a GQ signature,
which proves that Google signed the token but signs no one in. The result is
the pk_token. The client signs the pk_token with the identity key of the
bundle. A peer checks both before it pins the bundle, so the admins of the
Firebase project cannot swap a bundle.
"""

import base64
import binascii
import hashlib
import json
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import jwt
import syft_crypto_python as syc
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

from syft.sync.connections.webrtc.firebase.gq import (
    InvalidGQSignature,
    gq_sign_jwt,
    gq_verify_jwt,
)
from syft.sync.peers.exceptions import UnprovenKeyBundleError

GOOGLE_JWKS_URL = "https://www.googleapis.com/oauth2/v3/certs"
# Google writes iss with or without the scheme.
GOOGLE_ISSUERS = ["https://accounts.google.com", "accounts.google.com"]
REQUIRED_CLAIMS = ["iss", "aud", "email", "email_verified", "nonce"]
# The fields of a key record, at keys/{email} in the Realtime Database.
BUNDLE_FIELD = "bundle"
PK_TOKEN_FIELD = "pk_token"
NONCE_RND_FIELD = "nonce_rnd"
SIG_FIELD = "sig"
RECORD_FIELDS = (BUNDLE_FIELD, PK_TOKEN_FIELD, NONCE_RND_FIELD, SIG_FIELD)

# token -> the public key of Google that signed it
SigningKeyOf = Callable[[str], Any]

# Fetches Google's keys at the first use, and keeps them for a while.
_google_keys = jwt.PyJWKClient(GOOGLE_JWKS_URL)


def google_signing_key(token: str) -> Any:
    """Return the key of Google that signed ``token``.

    Raises:
        jwt.PyJWKClientError: Google lists no key with the kid of ``token``,
            or cannot be reached.
    """
    return _google_keys.get_signing_key_from_jwt(token).key


def signing_key(signing_key_of: SigningKeyOf, token: str) -> Any:
    """Return the key that ``signing_key_of`` gives for ``token``.

    Raises:
        ConnectionError: Google's keys cannot be fetched.
        KeyAttestationError: Google lists no key with the kid of ``token``, or
            ``token`` is not a JWT.
    """
    try:
        return signing_key_of(token)
    except jwt.PyJWKClientConnectionError as err:
        raise ConnectionError(f"Could not fetch Google's keys: {err}") from err
    except jwt.PyJWKClientError as err:
        raise KeyAttestationError(
            f"Google lists no key that signed the token: {err}"
        ) from err
    except jwt.DecodeError as err:
        raise KeyAttestationError(f"The token is not a JWT: {err}") from err


def pk_token_of(id_token: str) -> str:
    """Return the pk_token of ``id_token``, a Google ID token: its RSA
    signature replaced by a GQ signature, so that it signs no one in.

    Raises:
        ConnectionError: Google's keys cannot be fetched.
        KeyAttestationError: Google did not sign ``id_token``.
    """
    key = signing_key(google_signing_key, id_token)
    try:
        return gq_sign_jwt(id_token, key)
    except InvalidGQSignature as err:
        raise KeyAttestationError(f"Google did not sign the ID token: {err}") from err


def own_project_attestor(attestation: "KeyAttestation") -> "GoogleOpenPubkeyAttestor":
    """Return the attestor of the project in which ``attestation`` was made:
    each pk_token must have the ``aud`` of its pk_token."""
    client_id = pk_token_claims(attestation.pk_token)["aud"]
    return GoogleOpenPubkeyAttestor(client_id, google_signing_key)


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
    # The Google ID token whose nonce commits to the bundle, with a GQ
    # signature in place of Google's RSA signature.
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

    ``exp`` and ``iat`` are ignored: a pk_token proves the bundle as long as
    Google lists the key that signed it.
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
        """Return the claims of ``pk_token`` after the checks of its GQ
        signature, ``iss``, ``aud`` and required claims.

        Raises:
            ConnectionError: Google's keys cannot be fetched.
            KeyAttestationError: the pk_token fails a check.
        """
        key = signing_key(self._signing_key_of, pk_token)
        try:
            gq_verify_jwt(pk_token, key)
        except InvalidGQSignature as err:
            raise KeyAttestationError(
                f"The GQ signature of the pk_token fails: {err}"
            ) from err
        claims = pk_token_claims(pk_token)
        check_claims(claims, self._client_id)
        return claims


def check_claims(claims: dict[str, Any], client_id: str) -> None:
    """Check that the pk_token has the required claims, Google as issuer, and
    ``client_id`` as audience.

    Raises:
        KeyAttestationError: a claim is missing or wrong.
    """
    missing = [claim for claim in REQUIRED_CLAIMS if claim not in claims]
    if missing:
        raise KeyAttestationError(f"The pk_token has no {missing} claims")
    if claims["iss"] not in GOOGLE_ISSUERS:
        raise KeyAttestationError(
            f"Expected a pk_token of Google, got iss {claims['iss']!r}"
        )
    if claims["aud"] != client_id:
        raise KeyAttestationError(
            f"Expected a pk_token for {client_id}, got aud {claims['aud']!r}"
        )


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

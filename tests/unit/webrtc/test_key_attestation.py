"""The checks of a key record before a client pins the bundle in it."""

import json
import time

import jwt
import pytest

from syft.sync.connections.webrtc.firebase.key_attestation import (
    BUNDLE_FIELD,
    PK_TOKEN_FIELD,
    SIG_FIELD,
    GoogleOpenPubkeyAttestor,
    KeyAttestation,
    KeyAttestationError,
    bundle_nonce,
)
from syft.sync.connections.webrtc.firebase.gq import gq_sign_jwt
from syft.sync.peers.peer_store import PeerStore
from tests.unit.webrtc.fake_google import (
    CLIENT_ID,
    TOKEN_LIFETIME_SECONDS,
    FakeGoogle,
)

DS = "ds@example.com"
OTHER = "other@example.com"
NONCE_RND = "5e1f0c2a"
# How far ahead of the local clock Google's clock runs in a test.
CLOCK_AHEAD_SECONDS = 60


@pytest.fixture
def google() -> FakeGoogle:
    return FakeGoogle()


@pytest.fixture
def attestor(google) -> GoogleOpenPubkeyAttestor:
    return GoogleOpenPubkeyAttestor(CLIENT_ID, google.signing_key)


def store_of(email: str, tmp_path) -> PeerStore:
    return PeerStore.create(email, tmp_path / email / "keys.json")


def pk_token_for(google: FakeGoogle, email: str, nonce: str, **claims) -> str:
    """A pk_token of ``google`` for ``email``: its ID token with a GQ
    signature."""
    id_token = google.id_token(email, nonce, **claims)
    return gq_sign_jwt(id_token, google.signing_key(id_token))


def record_of(
    google: FakeGoogle, store: PeerStore, email: str = DS, **claims
) -> dict[str, str]:
    """The key record of ``store``, with a pk_token for ``email``."""
    bundle = store.get_public_bundle()
    pk_token = pk_token_for(google, email, bundle_nonce(bundle, NONCE_RND), **claims)
    attestation = KeyAttestation.signed(
        bundle, pk_token, NONCE_RND, store.sign_with_identity_key
    )
    return attestation.record()


def test_expired_pk_token_attests_bundle(google, attestor, tmp_path):
    store = store_of(DS, tmp_path)
    issued = int(time.time()) - 2 * TOKEN_LIFETIME_SECONDS
    record = record_of(google, store, iat=issued, exp=issued + TOKEN_LIFETIME_SECONDS)

    assert attestor.attest(DS, record) == store.get_public_bundle()


def test_pk_token_issued_ahead_of_local_clock_attests_bundle(
    google, attestor, tmp_path
):
    store = store_of(DS, tmp_path)
    issued = int(time.time()) + CLOCK_AHEAD_SECONDS
    record = record_of(google, store, iat=issued, exp=issued + 3600)

    assert attestor.attest(DS, record) == store.get_public_bundle()


def test_pk_token_of_other_signer_is_refused(attestor, tmp_path):
    record = record_of(FakeGoogle(), store_of(DS, tmp_path))

    with pytest.raises(KeyAttestationError, match="GQ signature of the pk_token"):
        attestor.attest(DS, record)


def test_pk_token_of_retired_google_key_is_refused(google, tmp_path):
    def retired_key(pk_token: str) -> None:
        raise jwt.PyJWKClientError(f"Unable to find a signing key for {pk_token}")

    attestor = GoogleOpenPubkeyAttestor(CLIENT_ID, retired_key)

    with pytest.raises(KeyAttestationError, match="Google lists no key"):
        attestor.attest(DS, record_of(google, store_of(DS, tmp_path)))


def test_pk_token_for_other_client_is_refused(google, attestor, tmp_path):
    record = record_of(google, store_of(DS, tmp_path), aud="other-client")

    with pytest.raises(KeyAttestationError, match="got aud 'other-client'"):
        attestor.attest(DS, record)


def test_pk_token_for_other_email_is_refused(google, attestor, tmp_path):
    record = record_of(google, store_of(DS, tmp_path), email=OTHER)

    with pytest.raises(KeyAttestationError, match=f"got one for {OTHER}"):
        attestor.attest(DS, record)


def test_unverified_email_is_refused(google, attestor, tmp_path):
    record = record_of(google, store_of(DS, tmp_path), email_verified=False)

    with pytest.raises(KeyAttestationError, match="did not verify"):
        attestor.attest(DS, record)


def test_swapped_bundle_is_refused(google, attestor, tmp_path):
    record = record_of(google, store_of(DS, tmp_path))
    other_bundle = store_of(OTHER, tmp_path).get_public_bundle()
    record[BUNDLE_FIELD] = json.dumps(other_bundle)

    with pytest.raises(KeyAttestationError, match="does not commit to the bundle"):
        attestor.attest(DS, record)


def test_pk_token_that_is_no_jwt_is_refused(google, attestor, tmp_path):
    record = record_of(google, store_of(DS, tmp_path))
    record[PK_TOKEN_FIELD] = "not-a-jwt"

    with pytest.raises(KeyAttestationError, match="not a JWT"):
        attestor.attest(DS, record)


def test_sig_that_is_no_base64_is_refused(google, attestor, tmp_path):
    record = record_of(google, store_of(DS, tmp_path))
    record[SIG_FIELD] = "abc"

    with pytest.raises(KeyAttestationError, match="not base64url"):
        attestor.attest(DS, record)


def test_bundle_that_is_no_did_document_is_refused(google, attestor):
    bundle = {"not": "a DID document"}
    pk_token = pk_token_for(google, DS, bundle_nonce(bundle, NONCE_RND))
    record = KeyAttestation(bundle, pk_token, NONCE_RND, "AAAA").record()

    with pytest.raises(KeyAttestationError, match="not a key bundle"):
        attestor.attest(DS, record)


def test_sig_by_other_identity_key_is_refused(google, attestor, tmp_path):
    store, other_store = store_of(DS, tmp_path), store_of(OTHER, tmp_path)
    bundle = store.get_public_bundle()
    pk_token = pk_token_for(google, DS, bundle_nonce(bundle, NONCE_RND))
    record = KeyAttestation.signed(
        bundle, pk_token, NONCE_RND, other_store.sign_with_identity_key
    ).record()

    with pytest.raises(KeyAttestationError, match="not by the identity key"):
        attestor.attest(DS, record)

"""The checks of a key record before a client pins the bundle in it."""

import json
import time

import jwt
import pytest

from syft.sync.connections.webrtc.firebase.key_bundle_proof import (
    BUNDLE_FIELD,
    PK_TOKEN_FIELD,
    SIG_FIELD,
    GooglePkTokenVerifier,
    KeyBundleProof,
    KeyBundleProofError,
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
def fake_google() -> FakeGoogle:
    return FakeGoogle()


@pytest.fixture
def verifier(fake_google) -> GooglePkTokenVerifier:
    return GooglePkTokenVerifier(CLIENT_ID, fake_google.fetch_signing_key)


def create_peer_store(email: str, tmp_path) -> PeerStore:
    return PeerStore.create(email, tmp_path / email / "keys.json")


def make_pk_token(fake_google: FakeGoogle, email: str, nonce: str, **claims) -> str:
    """A pk_token of ``fake_google`` for ``email``: its ID token with a GQ
    signature."""
    id_token = fake_google.id_token(email, nonce, **claims)
    return gq_sign_jwt(id_token, fake_google.fetch_signing_key(id_token))


def build_key_record(
    fake_google: FakeGoogle, peer_store: PeerStore, email: str = DS, **claims
) -> dict[str, str]:
    """The key record of ``peer_store``, with a pk_token for ``email``."""
    bundle = peer_store.get_public_bundle()
    pk_token = make_pk_token(
        fake_google, email, bundle_nonce(bundle, NONCE_RND), **claims
    )
    signature = peer_store.sign_with_identity_key(pk_token.encode())
    proof = KeyBundleProof.from_signature(bundle, pk_token, NONCE_RND, signature)
    return proof.to_record()


def test_expired_pk_token_proves_bundle(fake_google, verifier, tmp_path):
    peer_store = create_peer_store(DS, tmp_path)
    issued = int(time.time()) - 2 * TOKEN_LIFETIME_SECONDS
    record = build_key_record(
        fake_google, peer_store, iat=issued, exp=issued + TOKEN_LIFETIME_SECONDS
    )

    assert verifier.verify(DS, record) == peer_store.get_public_bundle()


def test_pk_token_issued_ahead_of_local_clock_proves_bundle(
    fake_google, verifier, tmp_path
):
    peer_store = create_peer_store(DS, tmp_path)
    issued = int(time.time()) + CLOCK_AHEAD_SECONDS
    record = build_key_record(fake_google, peer_store, iat=issued, exp=issued + 3600)

    assert verifier.verify(DS, record) == peer_store.get_public_bundle()


def test_pk_token_of_other_signer_is_refused(verifier, tmp_path):
    record = build_key_record(FakeGoogle(), create_peer_store(DS, tmp_path))

    with pytest.raises(KeyBundleProofError, match="GQ signature of the pk_token"):
        verifier.verify(DS, record)


def test_pk_token_of_retired_google_key_is_refused(fake_google, tmp_path):
    def raise_key_not_listed(pk_token: str) -> None:
        raise jwt.PyJWKClientError(f"Unable to find a signing key for {pk_token}")

    verifier = GooglePkTokenVerifier(CLIENT_ID, raise_key_not_listed)

    with pytest.raises(KeyBundleProofError, match="Google lists no key"):
        verifier.verify(
            DS, build_key_record(fake_google, create_peer_store(DS, tmp_path))
        )


def test_pk_token_for_other_client_is_refused(fake_google, verifier, tmp_path):
    record = build_key_record(
        fake_google, create_peer_store(DS, tmp_path), aud="other-client"
    )

    with pytest.raises(KeyBundleProofError, match="got aud 'other-client'"):
        verifier.verify(DS, record)


def test_pk_token_for_other_email_is_refused(fake_google, verifier, tmp_path):
    record = build_key_record(fake_google, create_peer_store(DS, tmp_path), email=OTHER)

    with pytest.raises(KeyBundleProofError, match=f"got one for {OTHER}"):
        verifier.verify(DS, record)


def test_unverified_email_is_refused(fake_google, verifier, tmp_path):
    record = build_key_record(
        fake_google, create_peer_store(DS, tmp_path), email_verified=False
    )

    with pytest.raises(KeyBundleProofError, match="did not verify"):
        verifier.verify(DS, record)


def test_swapped_bundle_is_refused(fake_google, verifier, tmp_path):
    record = build_key_record(fake_google, create_peer_store(DS, tmp_path))
    other_bundle = create_peer_store(OTHER, tmp_path).get_public_bundle()
    record[BUNDLE_FIELD] = json.dumps(other_bundle)

    with pytest.raises(KeyBundleProofError, match="does not commit to the bundle"):
        verifier.verify(DS, record)


def test_pk_token_that_is_no_jwt_is_refused(fake_google, verifier, tmp_path):
    record = build_key_record(fake_google, create_peer_store(DS, tmp_path))
    record[PK_TOKEN_FIELD] = "not-a-jwt"

    with pytest.raises(KeyBundleProofError, match="not a JWT"):
        verifier.verify(DS, record)


def test_sig_that_is_no_base64_is_refused(fake_google, verifier, tmp_path):
    record = build_key_record(fake_google, create_peer_store(DS, tmp_path))
    record[SIG_FIELD] = "abc"

    with pytest.raises(KeyBundleProofError, match="not base64url"):
        verifier.verify(DS, record)


def test_bundle_that_is_no_did_document_is_refused(fake_google, verifier):
    bundle = {"not": "a DID document"}
    pk_token = make_pk_token(fake_google, DS, bundle_nonce(bundle, NONCE_RND))
    record = KeyBundleProof(bundle, pk_token, NONCE_RND, "AAAA").to_record()

    with pytest.raises(KeyBundleProofError, match="not a key bundle"):
        verifier.verify(DS, record)


def test_sig_by_other_identity_key_is_refused(fake_google, verifier, tmp_path):
    peer_store, other_peer_store = (
        create_peer_store(DS, tmp_path),
        create_peer_store(OTHER, tmp_path),
    )
    bundle = peer_store.get_public_bundle()
    pk_token = make_pk_token(fake_google, DS, bundle_nonce(bundle, NONCE_RND))
    other_signature = other_peer_store.sign_with_identity_key(pk_token.encode())
    record = KeyBundleProof.from_signature(
        bundle, pk_token, NONCE_RND, other_signature
    ).to_record()

    with pytest.raises(KeyBundleProofError, match="not by the identity key"):
        verifier.verify(DS, record)

"""GQ signatures: a JWT whose RS256 signature is replaced by a GQ signature
still proves what the issuer signed, and signs no one in."""

import jwt
import pytest

from syft.sync.connections.webrtc.firebase.gq import (
    InvalidGQSignatureError,
    b64url_decode,
    b64url_encode,
    gq_sign_jwt,
    gq_verify_jwt,
)
from tests.unit.webrtc.fake_google import CLIENT_ID, FakeGoogle

DS = "ds@example.com"


@pytest.fixture
def fake_google() -> FakeGoogle:
    return FakeGoogle()


def test_gq_token_proves_signature_of_issuer(fake_google):
    id_token = fake_google.id_token(DS, "nonce")
    key = fake_google.fetch_signing_key(id_token)

    gq_token = gq_sign_jwt(id_token, key)

    gq_verify_jwt(gq_token, key)
    assert gq_token.rsplit(".", 1)[0] == id_token.rsplit(".", 1)[0]


def test_gq_token_is_refused_as_rs256_jwt(fake_google):
    id_token = fake_google.id_token(DS, "nonce")
    key = fake_google.fetch_signing_key(id_token)
    gq_token = gq_sign_jwt(id_token, key)

    # As Firebase checks a Google ID token before it signs a user in.
    with pytest.raises(jwt.InvalidSignatureError):
        jwt.decode(gq_token, key, algorithms=["RS256"], audience=CLIENT_ID)


def test_gq_token_with_other_payload_is_refused(fake_google):
    id_token = fake_google.id_token(DS, "nonce")
    key = fake_google.fetch_signing_key(id_token)
    header, _, gq_signature = gq_sign_jwt(id_token, key).split(".")
    other_payload = fake_google.id_token("other@example.com", "nonce").split(".")[1]

    with pytest.raises(InvalidGQSignatureError, match="does not prove"):
        gq_verify_jwt(f"{header}.{other_payload}.{gq_signature}", key)


def test_truncated_gq_signature_is_refused(fake_google):
    id_token = fake_google.id_token(DS, "nonce")
    key = fake_google.fetch_signing_key(id_token)
    header, payload, gq_signature = gq_sign_jwt(id_token, key).split(".")
    truncated = b64url_encode(b64url_decode(gq_signature)[:-1])

    with pytest.raises(InvalidGQSignatureError, match="Expected a GQ signature"):
        gq_verify_jwt(f"{header}.{payload}.{truncated}", key)


def test_token_of_other_signer_is_not_gq_signed(fake_google):
    id_token = FakeGoogle().id_token(DS, "nonce")

    with pytest.raises(InvalidGQSignatureError, match="not the RS256 signature"):
        gq_sign_jwt(id_token, fake_google.fetch_signing_key(id_token))

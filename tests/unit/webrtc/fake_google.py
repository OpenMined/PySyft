"""A stand-in for Google that signs pk_tokens with a test RSA key."""

import time
from typing import Any

import jwt
from cryptography.hazmat.primitives.asymmetric import rsa

CLIENT_ID = "test-client.apps.googleusercontent.com"
ISSUER = "https://accounts.google.com"
KID = "test-kid"
# The lifetime of a Google ID token.
TOKEN_LIFETIME_SECONDS = 3600


class FakeGoogle:
    def __init__(self):
        self._key = rsa.generate_private_key(public_exponent=65537, key_size=2048)

    def pk_token(self, email: str, nonce: str, **claims: Any) -> str:
        """Return a pk_token for ``email`` with ``nonce``. It has expired, as
        each pk_token in the key directory has. ``claims`` replace claims."""
        issued = int(time.time()) - 2 * TOKEN_LIFETIME_SECONDS
        payload = {
            "iss": ISSUER,
            "aud": CLIENT_ID,
            "sub": email,
            "email": email,
            "email_verified": True,
            "nonce": nonce,
            "iat": issued,
            "exp": issued + TOKEN_LIFETIME_SECONDS,
            **claims,
        }
        return jwt.encode(payload, self._key, algorithm="RS256", headers={"kid": KID})

    def signing_key(self, pk_token: str) -> Any:
        """The ``SigningKeyOf`` of this stand-in. Like Google's key lookup, it
        reads the header of ``pk_token`` first."""
        jwt.get_unverified_header(pk_token)
        return self._key.public_key()

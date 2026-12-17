"""A stand-in for Google that signs ID tokens with a test RSA key."""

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

    def id_token(self, email: str, nonce: str, **claims: Any) -> str:
        """Return a new RS256 ID token for ``email`` with ``nonce``. ``claims``
        replace claims."""
        issued = int(time.time())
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

    def fetch_signing_key(self, token: str) -> Any:
        """The ``FetchSigningKey`` of this stand-in. Like Google's key lookup, it
        reads the header of ``token`` first."""
        jwt.get_unverified_header(token)
        return self._key.public_key()

"""GQ signatures for RS256 JWTs, as OpenPubkey uses them.

A GQ (Guillou-Quisquater) signature is a zero-knowledge proof that its maker
knows the RSA signature of a JWT, and it does not show that signature. A JWT
whose RSA signature is replaced by a GQ signature still proves that the issuer
signed its header and payload. But no service accepts it as the original JWT,
so it signs no one in.

The RSA signature x of a JWT satisfies x^e = J (mod n), where J is the
EMSA-PKCS1-v1_5 encoding of the SHA-256 digest of its signing input. The
proof is non-interactive (Fiat-Shamir): for each round, the prover commits
W = r^e, and answers z = r * x^d for a challenge d below e. The verifier
recomputes W = z^e * J^-d and the challenges.
"""

import base64
import binascii
import hashlib
import hmac
import json
import secrets

from cryptography.hazmat.primitives.asymmetric.rsa import RSAPublicKey

# The exponent of each RSA key that this module accepts. It is prime, and each
# challenge is below it.
RSA_EXPONENT = 65537
CHALLENGE_BYTES_PER_ROUND = 2
# A forger guesses the challenges of all rounds with a chance of 2**-256.
GQ_ROUNDS = 16
CHALLENGE_BYTES = GQ_ROUNDS * CHALLENGE_BYTES_PER_ROUND
DOMAIN = b"syft-gq-rs256-v1"
JWT_ALGORITHM = "RS256"
# The DER prefix of a SHA-256 DigestInfo (RFC 8017, section 9.2).
SHA256_DIGEST_INFO = bytes.fromhex("3031300d060960864801650304020105000420")


class InvalidGQSignature(ValueError):
    """A GQ signature, or the JWT that holds it, fails a check."""


def gq_sign_jwt(jwt_token: str, public_key: RSAPublicKey) -> str:
    """Return ``jwt_token`` with its RS256 signature replaced by a GQ signature.

    The header and the payload stay as the issuer signed them.

    Raises:
        InvalidGQSignature: ``jwt_token`` is not an RS256 JWT that
            ``public_key`` signed.
    """
    header_b64, payload_b64, signature_b64 = jwt_segments(jwt_token)
    gq_signature = gq_prove(
        f"{header_b64}.{payload_b64}".encode(), b64url_decode(signature_b64), public_key
    )
    return f"{header_b64}.{payload_b64}.{b64url_encode(gq_signature)}"


def gq_verify_jwt(gq_token: str, public_key: RSAPublicKey) -> None:
    """Check that the GQ signature of ``gq_token`` proves that ``public_key``
    signed its header and payload with RS256.

    Raises:
        InvalidGQSignature: the check fails, or ``gq_token`` is not a JWT.
    """
    header_b64, payload_b64, gq_signature_b64 = jwt_segments(gq_token)
    gq_verify(
        f"{header_b64}.{payload_b64}".encode(),
        b64url_decode(gq_signature_b64),
        public_key,
    )


def gq_prove(
    signing_input: bytes, rsa_signature: bytes, public_key: RSAPublicKey
) -> bytes:
    """Return a GQ signature: a proof of knowledge of ``rsa_signature``, the
    RS256 signature of ``signing_input`` by ``public_key``.

    Raises:
        InvalidGQSignature: ``rsa_signature`` is not that signature.
    """
    modulus, size = rsa_modulus(public_key)
    representative = message_representative(signing_input, size)
    secret = int.from_bytes(rsa_signature, "big")
    if pow(secret, RSA_EXPONENT, modulus) != representative:
        raise InvalidGQSignature(
            "The RSA signature is not the RS256 signature of the signing input"
        )
    nonces = [secrets.randbelow(modulus - 2) + 2 for _ in range(GQ_ROUNDS)]
    commitments = [pow(nonce, RSA_EXPONENT, modulus) for nonce in nonces]
    challenge = challenge_of(modulus, size, representative, commitments)
    responses = [
        nonce * pow(secret, d, modulus) % modulus
        for nonce, d in zip(nonces, round_challenges(challenge))
    ]
    return challenge + b"".join(z.to_bytes(size, "big") for z in responses)


def gq_verify(
    signing_input: bytes, gq_signature: bytes, public_key: RSAPublicKey
) -> None:
    """Check that ``gq_signature`` proves the RS256 signature of
    ``signing_input`` by ``public_key``.

    Raises:
        InvalidGQSignature: the check fails.
    """
    modulus, size = rsa_modulus(public_key)
    if len(gq_signature) != CHALLENGE_BYTES + GQ_ROUNDS * size:
        raise InvalidGQSignature(
            f"Expected a GQ signature of {CHALLENGE_BYTES + GQ_ROUNDS * size} "
            f"bytes, got {len(gq_signature)}"
        )
    challenge = gq_signature[:CHALLENGE_BYTES]
    responses = [
        int.from_bytes(gq_signature[start : start + size], "big")
        for start in range(CHALLENGE_BYTES, len(gq_signature), size)
    ]
    if not all(0 < z < modulus for z in responses):
        raise InvalidGQSignature("A response of the GQ signature is out of range")
    representative = message_representative(signing_input, size)
    inverse = pow(representative, -1, modulus)
    commitments = [
        pow(z, RSA_EXPONENT, modulus) * pow(inverse, d, modulus) % modulus
        for z, d in zip(responses, round_challenges(challenge))
    ]
    expected = challenge_of(modulus, size, representative, commitments)
    if not hmac.compare_digest(challenge, expected):
        raise InvalidGQSignature(
            "The GQ signature does not prove an RS256 signature by this key"
        )


def rsa_modulus(public_key: RSAPublicKey) -> tuple[int, int]:
    """Return the modulus of ``public_key`` and its size in bytes.

    Raises:
        InvalidGQSignature: the exponent of ``public_key`` is not
            ``RSA_EXPONENT``.
    """
    numbers = public_key.public_numbers()
    if numbers.e != RSA_EXPONENT:
        raise InvalidGQSignature(
            f"Expected an RSA key with exponent {RSA_EXPONENT}, got {numbers.e}"
        )
    return numbers.n, (numbers.n.bit_length() + 7) // 8


def message_representative(signing_input: bytes, size: int) -> int:
    """Return the EMSA-PKCS1-v1_5 encoding of the SHA-256 digest of
    ``signing_input``, as an integer: the RS256 signature raised to the
    exponent (RFC 8017, section 9.2)."""
    digest_info = SHA256_DIGEST_INFO + hashlib.sha256(signing_input).digest()
    padding = b"\xff" * (size - len(digest_info) - 3)
    return int.from_bytes(b"\x00\x01" + padding + b"\x00" + digest_info, "big")


def challenge_of(
    modulus: int, size: int, representative: int, commitments: list[int]
) -> bytes:
    """Return the Fiat-Shamir challenge of all rounds."""
    digest = hashlib.sha256(DOMAIN)
    for value in (modulus, representative, *commitments):
        digest.update(value.to_bytes(size, "big"))
    return digest.digest()


def round_challenges(challenge: bytes) -> list[int]:
    """Split ``challenge`` into one challenge per round, each below
    ``RSA_EXPONENT``."""
    return [
        int.from_bytes(challenge[start : start + CHALLENGE_BYTES_PER_ROUND], "big")
        for start in range(0, CHALLENGE_BYTES, CHALLENGE_BYTES_PER_ROUND)
    ]


def jwt_segments(jwt_token: str) -> tuple[str, str, str]:
    """Return the header, payload and signature segments of an RS256 JWT.

    Raises:
        InvalidGQSignature: ``jwt_token`` is not an RS256 JWT.
    """
    segments = jwt_token.split(".")
    if len(segments) != 3:
        raise InvalidGQSignature(
            f"Expected a JWT of 3 segments, got {len(segments)} segments"
        )
    header_b64, payload_b64, signature_b64 = segments
    try:
        algorithm = json.loads(b64url_decode(header_b64))["alg"]
    except (ValueError, KeyError, TypeError) as err:
        raise InvalidGQSignature(f"The JWT header is not readable: {err!r}") from err
    if algorithm != JWT_ALGORITHM:
        raise InvalidGQSignature(f"Expected an {JWT_ALGORITHM} JWT, got {algorithm}")
    return header_b64, payload_b64, signature_b64


def b64url_decode(text: str) -> bytes:
    """Return the bytes of ``text``, base64url with or without padding.

    Raises:
        InvalidGQSignature: ``text`` is not base64url.
    """
    try:
        return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))
    except binascii.Error as err:
        raise InvalidGQSignature(f"Expected base64url, got {text[:20]!r}") from err


def b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()

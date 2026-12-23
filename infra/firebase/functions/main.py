"""The Cloud Function that gives syft's WebRTC clients TURN credentials."""

import json
import logging

from cloudflare_turn import CloudflareTurnConfig, generate_ice_servers
from firebase_admin import auth, db, initialize_app
from firebase_functions import https_fn
from firebase_functions.params import SecretParam

# The syft client builds the URL of the function from this region.
REGION = "us-central1"
# The offering client opens a new peer connection before this time ends.
CREDENTIALS_LIFETIME_SECONDS = 4 * 3600
BEARER_PREFIX = "Bearer "
CLOUDFLARE_TURN_KEY_ID = SecretParam("CLOUDFLARE_TURN_KEY_ID")
CLOUDFLARE_TURN_KEY_API_TOKEN = SecretParam("CLOUDFLARE_TURN_KEY_API_TOKEN")

logger = logging.getLogger(__name__)
initialize_app()


@https_fn.on_request(
    region=REGION, secrets=[CLOUDFLARE_TURN_KEY_ID, CLOUDFLARE_TURN_KEY_API_TOKEN]
)
def turn_credentials(request: https_fn.Request) -> https_fn.Response:
    """Return ``{"ice_servers": [...], "lifetime_seconds": ...}`` with new TURN
    credentials.

    The request must carry the Firebase ID token of a user with a verified
    email, as ``Authorization: Bearer <token>``. Only a user who accepts a peer
    in ``acl/`` gets credentials, because only a peer connection needs them.
    """
    authorization_header = request.headers.get("Authorization", "")
    if not authorization_header.startswith(BEARER_PREFIX):
        return error_response(401, "Send a Firebase ID token as a Bearer token")
    try:
        decoded_token = auth.verify_id_token(
            authorization_header.removeprefix(BEARER_PREFIX)
        )
    except (auth.InvalidIdTokenError, ValueError) as err:
        # The reason can describe the setup of the function, so only the log
        # of the function gets it.
        logger.warning("Refused a Firebase ID token: %r", err)
        return error_response(401, "The Firebase ID token is not valid")
    if decoded_token.get("email_verified") is not True:
        return error_response(403, "The email of the user is not verified")
    if not accepts_any_peer(decoded_token["email"]):
        return error_response(
            403, "Only a user who accepts a peer gets TURN credentials"
        )
    config = CloudflareTurnConfig(
        key_id=CLOUDFLARE_TURN_KEY_ID.value,
        api_token=CLOUDFLARE_TURN_KEY_API_TOKEN.value,
        lifetime_seconds=CREDENTIALS_LIFETIME_SECONDS,
    )
    body = json.dumps(
        {
            "ice_servers": generate_ice_servers(config),
            "lifetime_seconds": CREDENTIALS_LIFETIME_SECONDS,
        }
    )
    return https_fn.Response(body, status=200, content_type="application/json")


def accepts_any_peer(email: str) -> bool:
    """Return whether the user of ``email`` accepts at least one peer in
    ``acl/``, as a syft client does for each peer it connects to."""
    accepted_peers = db.reference(f"acl/{email_key(email)}").get()
    return accepted_peers is not None and True in accepted_peers.values()


def email_key(email: str) -> str:
    """Return the database key of ``email``, as syft's ``email_key`` and the
    database rules write it. The function does not ship syft."""
    return email.lower().replace(".", ",")


def error_response(status: int, reason: str) -> https_fn.Response:
    body = json.dumps({"error": reason})
    return https_fn.Response(body, status=status, content_type="application/json")

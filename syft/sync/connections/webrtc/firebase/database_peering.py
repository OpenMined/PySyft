"""Peering through the Realtime Database: peer requests, acl/, the peer list,
key bundles and peer info.

infra/firebase/database.rules.json has the paths and who may read and write them.
The peer list is in peers/{owner}, as SYFT_peers.json is on Drive: only its owner
reads and writes it.
"""

import json
from dataclasses import dataclass

from syft_migration import MigrationError

from syft.sync.connections.naming import PEERS_META_KEY, SYFT_PEERS_VERSION
from syft.sync.connections.protocols import PeeringConnection
from syft.sync.connections.webrtc.firebase.database import (
    FirebaseDatabaseClient,
    email_key,
    email_of_key,
)
from syft.sync.peers.peer import PeerState
from syft.sync.utils.syftbox_utils import lowercase_email
from syft.sync.version.exceptions import UnreadablePeerInfoError
from syft.sync.version.peer_info import PeerInfo

# A request from a peer in one of these states needs no decision.
DECIDED_STATES = (PeerState.ACCEPTED.value, PeerState.REJECTED.value)
STATE_FIELD = "state"
# The pinned key bundle of a peer, as JSON text: a database key cannot hold
# every character that a bundle holds.
BUNDLE_FIELD = "public_encryption_bundle"


def peer_requests_path(receiver: str) -> str:
    """Return the node of the requests to peer with ``receiver``."""
    return f"requests/{email_key(receiver)}"


def acl_path(owner: str) -> str:
    """Return the node of the peers that ``owner`` accepts."""
    return f"acl/{email_key(owner)}"


def peer_registry_path(owner: str) -> str:
    """Return the node of the peer list of ``owner``."""
    return f"peers/{email_key(owner)}"


def peer_registry_entry(stored: dict) -> dict:
    """Return the peer list entry of ``stored``, with its key bundle as a dict.

    Returns:
        ``{"state": str, "public_encryption_bundle": dict}``, with no bundle
        key when ``stored`` has none.
    """
    entry = {STATE_FIELD: stored[STATE_FIELD]}
    if BUNDLE_FIELD in stored:
        entry[BUNDLE_FIELD] = json.loads(stored[BUNDLE_FIELD])
    return entry


def key_bundle_path(email: str) -> str:
    return f"keys/{email_key(email)}"


def peer_info_path(owner: str, reader: str) -> str:
    """Return the node of the peer info that ``owner`` shares with ``reader``."""
    return f"info/{email_key(owner)}/{email_key(reader)}"


@dataclass(frozen=True)
class FirebaseDatabasePeeringConfig:
    # The email of this client. Peers see it as spelled here.
    email: str

    def __post_init__(self) -> None:
        if not self.email:
            raise ValueError("email must not be empty")


class FirebaseDatabasePeeringConnection(PeeringConnection):
    """``PeeringConnection`` through the Realtime Database. It works from any
    thread."""

    def __init__(
        self, config: FirebaseDatabasePeeringConfig, database: FirebaseDatabaseClient
    ):
        self._config = config
        self._database = database

    def whoami(self) -> str:
        return self._config.email

    def open_channels(self, peer: str) -> None:
        """Ask ``peer`` to peer, and let it send signals to this client.

        WebRTC opens the channel when both peers are online.
        """
        me = self._config.email
        self._database.update(
            {
                f"{peer_requests_path(peer)}/{email_key(me)}": me,
                f"{acl_path(me)}/{email_key(peer)}": True,
            }
        )

    def incoming_peer_requests(self) -> list[str]:
        """Return the emails, in lower case, that asked to peer and have no
        decision yet."""
        requests = self._database.get(peer_requests_path(self._config.email))
        senders = (
            [] if requests is None else [lowercase_email(s) for s in requests.values()]
        )
        peer_registry = self.read_peer_registry()
        return [
            sender
            for sender in senders
            if sender not in peer_registry
            or peer_registry[sender][STATE_FIELD] not in DECIDED_STATES
        ]

    def read_peer_registry(self, force_download: bool = False) -> dict:
        """Return the peer list in peers/{me}.

        Maps each peer email in lower case to ``{"state": str,
        "public_encryption_bundle": dict}``, and ``_meta`` to ``{"version":
        int}``. Each call reads the database, so ``force_download`` changes
        nothing.
        """
        stored = self._database.get(peer_registry_path(self._config.email))
        if stored is None:
            return {}
        # peer email -> {"state", "public_encryption_bundle"}
        peer_registry = {
            email_of_key(key): peer_registry_entry(value)
            for key, value in stored.items()
            if key != PEERS_META_KEY
        }
        if PEERS_META_KEY in stored:
            peer_registry[PEERS_META_KEY] = stored[PEERS_META_KEY]
        return peer_registry

    def update_peer_registry(
        self, peer: str, state: str, public_encryption_bundle: dict | None = None
    ) -> None:
        """Record the state of ``peer``, and its key bundle when given, in one
        write."""
        registry_path = peer_registry_path(self._config.email)
        entry_path = f"{registry_path}/{email_key(peer)}"
        updates = {
            f"{entry_path}/{STATE_FIELD}": state,
            f"{registry_path}/{PEERS_META_KEY}": {"version": SYFT_PEERS_VERSION},
        }
        if public_encryption_bundle is not None:
            updates[f"{entry_path}/{BUNDLE_FIELD}"] = json.dumps(
                public_encryption_bundle
            )
        self._database.update(updates)

    def delete_peer_registry(self) -> None:
        """Delete the peer list of this client, in peers/{me}."""
        self._database.delete(peer_registry_path(self._config.email))

    def publish_key_bundle(self, peer: str, bundle_json: str) -> None:
        """Publish the key bundle of this client, the same for every peer."""
        self._database.put(key_bundle_path(self._config.email), bundle_json)

    def grant_key_bundle_read(self, peer: str) -> None:
        """Do nothing: every signed-in user can read keys/, the key directory."""

    def read_own_key_bundle(self, peer: str) -> str | None:
        return self._database.get(key_bundle_path(self._config.email))

    def read_peer_key_bundle(self, peer: str) -> str | None:
        return self._database.get(key_bundle_path(peer))

    def publish_peer_info(self, peer_info: PeerInfo) -> None:
        """Write ``peer_info`` for this client, and for each peer it accepts."""
        me = self._config.email
        accepted_peers = self._database.get(acl_path(me))
        reader_keys = (
            []
            if accepted_peers is None
            else [key for key, ok in accepted_peers.items() if ok]
        )
        paths = [peer_info_path(me, me)] + [
            peer_info_path(me, email_of_key(reader)) for reader in reader_keys
        ]
        self._write_peer_info(paths, peer_info)

    def read_own_peer_info(self) -> PeerInfo | None:
        return self._read_peer_info(self._config.email)

    def read_peer_info(self, peer: str) -> PeerInfo | None:
        return self._read_peer_info(peer)

    def grant_peer_info_read(self, peer: str, peer_info: PeerInfo) -> None:
        """Write ``peer_info`` for this client and for ``peer``."""
        me = self._config.email
        self._write_peer_info(
            [peer_info_path(me, me), peer_info_path(me, peer)], peer_info
        )

    def _write_peer_info(self, paths: list[str], peer_info: PeerInfo) -> None:
        data = peer_info.to_json()
        self._database.update({path: data for path in paths})

    def _read_peer_info(self, owner: str) -> PeerInfo | None:
        """Return the peer info that ``owner`` shares with this client, or None
        if it shares none."""
        data = self._database.get(peer_info_path(owner, self._config.email))
        if data is None:
            return None
        try:
            return PeerInfo.from_json(data)
        except (ValueError, MigrationError) as err:
            raise UnreadablePeerInfoError(
                f"Could not read the peer info of {owner}: {err}"
            ) from err

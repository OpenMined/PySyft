"""Peering through the Realtime Database: peer requests, acl/, key records and
peer info.

infra/firebase/database.rules.json has the paths and who may read and write them.
The peer list stays on local disk.
"""

import json
from dataclasses import dataclass
from pathlib import Path

from syft_migration import MigrationError

from syft.sync.connections.naming import PEERS_META_KEY, SYFT_PEERS_VERSION
from syft.sync.connections.protocols import PeeringConnection
from syft.sync.connections.webrtc.firebase.database import (
    RealtimeDatabase,
    email_key,
    email_of_key,
)
from syft.sync.connections.webrtc.firebase.key_attestation import (
    KeyAttestation,
    KeyAttestationError,
    KeyAttestor,
    pk_token_claims,
    pk_token_expired,
)
from syft.sync.peers.peer import PeerState
from syft.sync.sync.caches.persisted_dict import PersistedDict
from syft.sync.sync.constants import CACHE_DIR
from syft.sync.version.exceptions import UnreadablePeerInfoError
from syft.sync.version.peer_info import PeerInfo

# The peer list, under the syftbox folder.
PEER_REGISTRY_PATH = Path(CACHE_DIR) / "webrtc" / "SYFT_peers.json"
# A request from a peer in one of these states needs no decision.
DECIDED_STATES = (PeerState.ACCEPTED.value, PeerState.REJECTED.value)
# The peer manager publishes {PUBLIC_BUNDLE_KEY: bundle} as the bundle JSON.
PUBLIC_BUNDLE_KEY = "public_encryption_bundle"


def requests_path(receiver: str) -> str:
    """Return the node of the requests to peer with ``receiver``."""
    return f"requests/{email_key(receiver)}"


def acl_path(owner: str) -> str:
    """Return the node of the peers that ``owner`` accepts."""
    return f"acl/{email_key(owner)}"


def key_record_path(email: str) -> str:
    """Return the node of the key record of ``email``."""
    return f"keys/{email_key(email)}"


def bundle_json_of(bundle: dict) -> str:
    """Return ``bundle`` as the bundle JSON of the peer manager."""
    return json.dumps({PUBLIC_BUNDLE_KEY: bundle})


def peer_info_path(owner: str, reader: str) -> str:
    """Return the node of the peer info that ``owner`` shares with ``reader``."""
    return f"info/{email_key(owner)}/{email_key(reader)}"


@dataclass(frozen=True)
class DatabasePeeringConfig:
    # The email of this client. Peers see it as spelled here.
    email: str
    syftbox_folder: Path
    # The proof of the key bundle of this client, from its Google sign-in.
    attestation: KeyAttestation

    def __post_init__(self) -> None:
        if not self.email:
            raise ValueError("email must not be empty")
        attested_email = pk_token_claims(self.attestation.pk_token)["email"]
        if attested_email.lower() != self.email.lower():
            raise ValueError(
                f"Expected a key attestation for {self.email}, got one for "
                f"{attested_email}"
            )


class DatabasePeeringConnection(PeeringConnection):
    """``PeeringConnection`` through the Realtime Database. It works from any
    thread."""

    def __init__(
        self,
        config: DatabasePeeringConfig,
        database: RealtimeDatabase,
        attestor: KeyAttestor,
    ):
        """``attestor`` checks the key record of each peer."""
        self._config = config
        self._database = database
        self._attestor = attestor
        self._registry = PersistedDict(path=config.syftbox_folder / PEER_REGISTRY_PATH)
        # True once this client published its key record.
        self._key_record_published = False

    def whoami(self) -> str:
        return self._config.email

    def open_channels(self, peer: str) -> None:
        """Ask ``peer`` to peer, and let it send signals to this client.

        WebRTC opens the channel when both peers are online.
        """
        me = self._config.email
        self._database.update(
            {
                f"{requests_path(peer)}/{email_key(me)}": me,
                f"{acl_path(me)}/{email_key(peer)}": True,
            }
        )

    def incoming_requests(self) -> list[str]:
        """Return the emails that asked to peer, and have no decision yet.

        An email that is in the peer list comes back as the peer list spells it.
        """
        requests = self._database.get(requests_path(self._config.email))
        senders = [] if requests is None else list(requests.values())
        registry = dict(self._registry.items())
        # email in lower case -> the email as the peer list spells it
        spellings = {email.lower(): email for email in registry}
        emails = [spellings.get(sender.lower(), sender) for sender in senders]
        return [
            email
            for email in emails
            if email not in registry or registry[email]["state"] not in DECIDED_STATES
        ]

    def read_peer_registry(self, force_download: bool = False) -> dict:
        """Return the peer list on local disk.

        Each call reads the file, so ``force_download`` changes nothing.
        """
        return dict(self._registry.items())

    def update_peer_registry(
        self, peer: str, state: str, public_encryption_bundle: dict | None = None
    ) -> None:
        def update(entry: dict | None) -> dict:
            new_entry = {} if entry is None else dict(entry)
            new_entry["state"] = state
            if public_encryption_bundle is not None:
                new_entry["public_encryption_bundle"] = public_encryption_bundle
            return new_entry

        self._registry.update_entry(peer, update)
        self._registry.set(PEERS_META_KEY, {"version": SYFT_PEERS_VERSION})

    def publish_key_bundle(self, peer: str, bundle_json: str) -> None:
        """Publish the key record of this client, the same for every peer, if
        its pk_token has expired. Else ``maybe_publish_key_bundle`` publishes
        it later.

        Raises:
            ValueError: ``bundle_json`` holds another bundle than the one that
                the Google sign-in proves.
        """
        bundle = json.loads(bundle_json)[PUBLIC_BUNDLE_KEY]
        if bundle != self._config.attestation.bundle:
            raise ValueError(
                f"The keys of {self._config.email} changed after its Google "
                "sign-in. Log in again to sign in with the new keys."
            )
        self.maybe_publish_key_bundle()

    def maybe_publish_key_bundle(self) -> None:
        """Publish the key record of this client once its pk_token has
        expired, and once in the life of this client.

        Until it expires, the pk_token signs anyone in to Firebase as this
        user.

        Raises:
            ValueError: the published record of this account holds other keys.
        """
        attestation = self._config.attestation
        if self._key_record_published or not pk_token_expired(attestation.pk_token):
            return
        published = self._own_published_attestation()
        has_other_keys = (
            published is not None and published.bundle != attestation.bundle
        )
        if has_other_keys:
            raise ValueError(
                f"The key record published for {self._config.email} holds other "
                "keys: this account already has a key. Log in again with the key "
                "file of this account."
            )
        self._database.put(key_record_path(self._config.email), attestation.record())
        self._key_record_published = True

    def grant_key_bundle_read(self, peer: str) -> None:
        """Do nothing: every signed-in user can read keys/, the key directory."""

    def read_own_key_bundle(self, peer: str) -> str | None:
        """Return the bundle JSON of the published key record of this client,
        or None if it published none."""
        published = self._own_published_attestation()
        if published is None:
            return None
        return bundle_json_of(published.bundle)

    def _own_published_attestation(self) -> KeyAttestation | None:
        """Return the attestation in the key record of this account, or None if
        it published none.

        Raises:
            KeyAttestationError: the node holds no key record, such as a bundle
                string of an older client.
        """
        path = key_record_path(self._config.email)
        published = self._database.get(path)
        if published is None:
            return None
        try:
            return KeyAttestation.from_record(published)
        except KeyAttestationError as err:
            raise KeyAttestationError(
                f"{path} holds no key record, so this client cannot publish its "
                f"own: {err}; a project admin must delete it"
            ) from err

    def read_peer_key_bundle(self, peer: str) -> str | None:
        """Return the bundle JSON of the key record of ``peer``, or None if it
        published none.

        Raises:
            KeyAttestationError: the record fails a check, so ``peer`` is not
                proven to own the bundle.
            ConnectionError: Google's keys cannot be fetched.
        """
        record = self._database.get(key_record_path(peer))
        if record is None:
            return None
        return bundle_json_of(self._attestor.attest(peer, record))

    def publish_peer_info(self, peer_info: PeerInfo) -> None:
        """Write ``peer_info`` for this client, and for each peer it accepts."""
        me = self._config.email
        accepted = self._database.get(acl_path(me))
        readers = (
            [] if accepted is None else [key for key, ok in accepted.items() if ok]
        )
        paths = [peer_info_path(me, me)] + [
            peer_info_path(me, email_of_key(reader)) for reader in readers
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

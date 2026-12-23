"""The connections a backend provides, one abstract class for each job.

``P2PConnection`` carries messages between peers, ``OwnerStoreConnection`` and
``WatcherStoreConnection`` hold each role's own storage,
``CollectionsConnection`` shares datasets, and ``PeeringConnection`` finds and
trusts peers. A backend implements the classes it can. The sync layer above
never sees backend ids: it passes back the messages and handles a backend
returns.

Each class keeps its abstract methods to the few a backend must write. Methods
that only combine those are ordinary methods on the base class, which a
backend may override when it can do them faster.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Container
from pathlib import Path
from typing import TYPE_CHECKING, BinaryIO, Self

from pydantic import BaseModel, ConfigDict

from syft.sync.platforms.base_platform import BasePlatform
from syft.sync.connections.types import MessageKind, RawMessage, SendStatus

if TYPE_CHECKING:
    from syft.sync.connections.base_connection import (
        ConnectionConfig,
        FileCollection,
    )
    from syft.sync.version.peer_info import PeerInfo

# How far before ``after`` a connection that can return processed messages
# lists again, for messages that land after newer ones (a retried send, or
# notebook and syft-bg both writing). The receiver keeps the ids it received in
# that window, and passes them as ``already_received``.
OUTBOX_LOOKBACK_SECONDS = 60


class RouterConnection:
    """What every connection of the router does besides its own work."""

    def clone_for_thread(self) -> Self:
        """A copy that another thread may use. This one, unless its
        connection cannot be shared across threads."""
        return self

    def reset_caches(self) -> None:
        """Forget what was cached from the connection."""

    def start(self) -> None:
        """Make the first calls to the service of the connection. The build of
        a connection makes none, so the client calls this once it is built."""


class P2PConnection(RouterConnection, ABC):
    """Messages between peers, kept until the recipient has processed them.

    Sending and receiving each have their own confirmation:

    - Sender: a message is delivered once it is stored where the peer will
      find it. On Drive that is when the upload returns, so ``send`` returns
      ``DELIVERED``. On a live link such as WebRTC ``send`` returns ``QUEUED``,
      and ``delivered()`` reports the message once the peer has stored it and
      sent a receipt back.
    - Receiver: ``receive`` returns the messages not processed yet, and
      ``mark_processed`` finishes one. This stays with the receiver: nothing
      is sent back to the peer.
    """

    # Whether sent messages wait where the peer reads them until it processes
    # them, as in Drive's outbox, so the owner compacts the waiting ones. A live
    # link drops them on receipt.
    keeps_sent_messages: bool = False

    def accept_peers(self, peers: list[str]) -> None:
        """Accept new channels only from ``peers``, the approved peers of this
        client.

        A backend with live channels, such as WebRTC, refuses hellos and offers
        from other emails. Drive needs no channels, so here it does nothing.
        """

    def maybe_connect_to_peers(self, peers: list[str]) -> None:
        """Open a channel to each of ``peers`` that has none. Call
        ``accept_peers`` first.

        Drive needs no channels, so here it does nothing.
        """

    def maybe_raise_background_errors(self) -> None:
        """Raise the failures in the background since the last call, if there
        are any. Drive does no work in the background, so here it does
        nothing."""

    def close(self) -> None:
        """Close the channels to peers. Drive keeps no channel open, so here
        it does nothing."""

    def wait_for_receipts(self, timeout: float) -> list[str]:
        """Wait up to ``timeout`` seconds until every sent message has a
        receipt, and return the peers whose messages still have none. Drive
        stores each message in the peer's inbox when it sends it, so here it
        returns no peer."""
        return []

    @abstractmethod
    def send(
        self, peer: str, msg_id: str, data: bytes, kind: MessageKind
    ) -> SendStatus:
        """Send ``data`` to ``peer`` under ``msg_id``.

        ``msg_id`` is chosen by the sender and stays the same if the message is
        sent again, as after a stop. The peer then applies it once: the
        connection drops the second copy, or the peer skips it. ``kind`` lets a
        connection keep the two kinds apart, as Drive does with an inbox and an
        outbox.

        Raises:
            ConnectionUnavailableError: when the backend cannot be reached.
        """

    @abstractmethod
    def delivered(self) -> list[str]:
        """The ``msg_id`` of each queued message the peer stored since the last
        call. A connection that only returns ``DELIVERED`` returns nothing."""

    @abstractmethod
    def receive(
        self,
        peer: str,
        kind: MessageKind,
        after: str | None = None,
        max_messages: int | None = None,
        already_received: Container[str] = frozenset(),
        download_folder: Path | None = None,
    ) -> list[RawMessage]:
        """Messages of ``kind`` from ``peer`` that are not processed yet, oldest
        first, at most ``max_messages`` of them.

        With ``download_folder``, a connection that downloads the messages
        writes each one to a file there, and its ``RawMessage`` reads that file.
        Without, the messages are in memory.

        ``after`` is the ``msg_id`` of the newest message the receiver
        processed. A connection that can return processed messages again, as
        Drive does for an outbox message it could not archive, returns the
        later ones with no gap: a message it cannot return now ends the list.
        It may also list back up to ``OUTBOX_LOOKBACK_SECONDS`` before
        ``after`` for late messages, skipping the ones in ``already_received``.
        A connection that drops processed messages ignores both.

        A peer whose channel does not exist yet has no messages. The connection
        sets each ``RawMessage.sender`` from where the message came from.
        """

    @abstractmethod
    def mark_processed(self, message: RawMessage) -> None:
        """Record that ``message`` was processed, so ``receive`` does not return
        it again."""

    def mark_all_processed(self, messages: list[RawMessage]) -> None:
        """``mark_processed`` for each of ``messages``."""
        for message in messages:
            self.mark_processed(message)


class OwnerStoreConnection(RouterConnection, ABC):
    """The data owner's own storage: event log, checkpoints, rolling state.

    Only the owner writes and reads it, and it is never shared.
    """

    # -- event log -------------------------------------------------------------
    @abstractmethod
    def append_event(self, name: str, data: bytes) -> str:
        """Append one events message to the event log; return its handle."""

    @abstractmethod
    def list_event_handles(self, since_timestamp: float | None = None) -> list[str]:
        """Handles of the events messages sent after ``since_timestamp``, oldest
        first; every message when it is None."""

    @abstractmethod
    def fetch(self, handle: str) -> bytes:
        """The bytes stored under ``handle``."""

    def fetch_events_since(self, since_timestamp: float | None) -> list[bytes]:
        """The events messages sent after ``since_timestamp``, oldest first."""
        return [self.fetch(h) for h in self.list_event_handles(since_timestamp)]

    def fetch_all_events(self) -> list[bytes]:
        """Every events message in the event log, oldest first."""
        return self.fetch_events_since(None)

    def count_events_since(self, since_timestamp: float | None) -> int:
        """How many events messages were sent after ``since_timestamp``."""
        return len(self.list_event_handles(since_timestamp))

    # -- checkpoints -----------------------------------------------------------
    @abstractmethod
    def put_checkpoint(self, name: str, data: bytes) -> str:
        """Store a full checkpoint; it replaces every earlier one."""

    @abstractmethod
    def latest_checkpoint(self) -> bytes | None:
        """The newest full checkpoint, or None."""

    @abstractmethod
    def put_incremental(self, name: str, data: bytes) -> str:
        """Store an incremental checkpoint."""

    @abstractmethod
    def all_incrementals(self) -> list[bytes]:
        """Every incremental checkpoint since the last full one."""

    @abstractmethod
    def incremental_count(self) -> int:
        """How many incremental checkpoints are stored, without fetching them."""

    @abstractmethod
    def next_incremental_sequence(self) -> int:
        """The sequence number the next incremental checkpoint takes."""

    @abstractmethod
    def delete_incrementals(self) -> None:
        """Remove every incremental checkpoint."""

    # -- rolling state ---------------------------------------------------------
    @abstractmethod
    def put_rolling_state(self, name: str, data: bytes) -> str:
        """Store the rolling state, overwriting the previous one."""

    @abstractmethod
    def get_rolling_state(self) -> bytes | None:
        """The rolling state, or None."""

    @abstractmethod
    def delete_rolling_state(self) -> None:
        """Remove the rolling state."""

    # -- the whole account -----------------------------------------------------
    @abstractmethod
    def delete_all(self) -> int:
        """Delete everything this account stores, for every role, and return
        how many files and folders went."""


class WatcherStoreConnection(RouterConnection, ABC):
    """The data scientist's memory of what each owner sent it.

    One area per owner, in the scientist's own storage, never shared, so it
    survives a lost local disk such as a Colab runtime reset.
    """

    @abstractmethod
    def put_checkpoint(self, peer: str, source: BinaryIO) -> None:
        """Store a snapshot of every file received from ``peer``, read from
        ``source`` in chunks; it replaces the previous one."""

    @abstractmethod
    def get_checkpoint(self, peer: str, target: BinaryIO) -> bool:
        """Write the snapshot of files received from ``peer`` to ``target``, in
        chunks. False if there is none."""

    @abstractmethod
    def put_rolling_state(self, peer: str, source: BinaryIO) -> None:
        """Store the changes received from ``peer`` since the snapshot, and the
        ids of the messages already processed, read from ``source`` in chunks;
        it replaces the previous one."""

    @abstractmethod
    def get_rolling_state(self, peer: str, target: BinaryIO) -> bool:
        """Write the rolling state for ``peer`` to ``target``, in chunks. False
        if there is none."""

    @abstractmethod
    def reset(self, peer: str) -> None:
        """Forget everything received from ``peer``, before asking it to send
        everything again."""

    @abstractmethod
    def peers_with_saved_state(self) -> list[str]:
        """The peers that have a stored snapshot or rolling state."""


class CollectionsConnection(RouterConnection, ABC):
    """Sets of files a data owner shares with named readers (datasets)."""

    @abstractmethod
    def create(self, prefix: str, tag: str, content_hash: str, owner_email: str) -> str:
        """Create the collection if it does not exist; return its handle."""

    @abstractmethod
    def mark_shared_with_any(self, prefix: str, tag: str, content_hash: str) -> None:
        """Flag the collection as meant for every approved peer."""

    @abstractmethod
    def grant_read(
        self, prefix: str, tag: str, content_hash: str, users: list[str]
    ) -> None:
        """Let ``users`` read the collection. Granting twice is harmless."""

    @abstractmethod
    def upload(
        self, prefix: str, tag: str, content_hash: str, files: dict[str, bytes]
    ) -> None:
        """Store ``files`` in the collection."""

    @abstractmethod
    def list_mine_with_permissions(self, prefix: str) -> list[FileCollection]:
        """The collections I published under ``prefix``, with their flags."""

    def list_mine(self, prefix: str) -> list[str]:
        """The tags of the collections I published under ``prefix``, each once."""
        tags = (c.tag for c in self.list_mine_with_permissions(prefix))
        return list(dict.fromkeys(tags))

    @abstractmethod
    def delete(self, prefix: str, tag: str) -> None:
        """Remove every layout of ``tag`` published under ``prefix``."""

    @abstractmethod
    def delete_by_handle(self, handle: str) -> None:
        """Remove the one collection folder ``handle`` names."""

    @abstractmethod
    def list_shared_with_me(self, prefix: str) -> list[dict]:
        """Collections peers shared with me, each with owner_email, tag,
        content_hash and variant."""

    @abstractmethod
    def list_files(
        self, prefix: str, tag: str, content_hash: str, owner_email: str
    ) -> list[dict]:
        """The files of one shared collection, each with file_id and file_name."""

    @abstractmethod
    def fetch_file(self, handle: str) -> bytes:
        """The bytes of one collection file."""

    def update_cache_from_changes_feed(self) -> None:
        """Cache the folders and files that changed since the last call, such
        as the datasets that peers shared, so the lookups find them at once. A
        backend with no cache does nothing here."""

    def download(
        self, prefix: str, tag: str, content_hash: str, owner_email: str
    ) -> dict[str, bytes]:
        """Every file of one collection a peer shared with me, by file name."""
        files = self.list_files(prefix, tag, content_hash, owner_email)
        return {f["file_name"]: self.fetch_file(f["file_id"]) for f in files}


class PeeringConnection(RouterConnection, ABC):
    """Finding and trusting a peer: identity, channels, peer list, published
    documents."""

    @abstractmethod
    def open_channels(self, peer: str) -> None:
        """Create the message channels with ``peer`` and let it write to them."""

    @abstractmethod
    def incoming_peer_requests(self) -> list[str]:
        """Emails of peers who opened channels towards me."""

    # -- peer list -------------------------------------------------------------
    @abstractmethod
    def read_peer_registry(self, force_download: bool = False) -> dict:
        """My record of every peer and its state, keyed by email."""

    @abstractmethod
    def update_peer_registry(
        self, peer: str, state: str, public_encryption_bundle: dict | None = None
    ) -> None:
        """Record ``peer``'s state, and its key bundle when given."""

    def delete_peer_registry(self) -> None:
        """Delete the peer list of this account. On Drive, ``delete_all`` of the
        owner store deletes it with every other file, so here it does nothing."""

    # -- key bundles -----------------------------------------------------------
    @abstractmethod
    def publish_key_bundle(self, peer: str, bundle_json: str) -> None:
        """Publish my public key bundle for ``peer``."""

    @abstractmethod
    def grant_key_bundle_read(self, peer: str) -> None:
        """Let ``peer`` read the key bundles I publish."""

    @abstractmethod
    def read_own_key_bundle(self, peer: str) -> str | None:
        """The key bundle I published for ``peer``, or None."""

    @abstractmethod
    def read_peer_key_bundle(self, peer: str) -> str | None:
        """The key bundle ``peer`` published for me, or None."""

    # -- version documents -----------------------------------------------------
    @abstractmethod
    def publish_peer_info(self, peer_info: PeerInfo) -> None:
        """Publish my version document."""

    @abstractmethod
    def read_own_peer_info(self) -> PeerInfo | None:
        """My published version document, or None.

        Raises:
            ConnectionUnavailableError: when the backend cannot be reached.
            ValueError: when the document is not one this client reads.
        """

    @abstractmethod
    def read_peer_info(self, peer: str) -> PeerInfo | None:
        """``peer``'s published version document, or None.

        Raises:
            ConnectionUnavailableError: when the backend cannot be reached.
            ValueError: when the document is not one this client reads.
        """

    @abstractmethod
    def grant_peer_info_read(self, peer: str, peer_info: PeerInfo) -> None:
        """Let ``peer`` read my version document.

        When I have no document yet, publish ``peer_info`` first.
        """


# The fields of ``Connections``, one per connection.
CONNECTION_FIELDS = (
    "p2p_con",
    "owner_store_con",
    "watcher_store_con",
    "collections_con",
    "peering_con",
)


class Connections(BaseModel):
    """One connection for each job. The connections may come from different
    backends, though a peer's ``p2p_con`` and ``peering_con`` go together."""

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    p2p_con: P2PConnection
    owner_store_con: OwnerStoreConnection
    watcher_store_con: WatcherStoreConnection
    collections_con: CollectionsConnection
    peering_con: PeeringConnection
    # Recorded on each Peer so a peer list says which backend reaches it.
    platform: BasePlatform

    def all(self) -> list[RouterConnection]:
        """The connections, in ``CONNECTION_FIELDS`` order."""
        return [getattr(self, name) for name in CONNECTION_FIELDS]


class Transport(ABC):
    """The connections of a client over one transport, such as Google Drive or
    WebRTC. Each ``ConnectionConfig`` names its transport class."""

    @classmethod
    @abstractmethod
    def from_config(
        cls, config: ConnectionConfig, email: str, syftbox_folder: Path
    ) -> Self:
        """Return the transport of ``config`` for the client of ``email``."""

    @abstractmethod
    def build_connections(self) -> Connections:
        """Return a connection over this transport for each job of the
        router. Call it once."""

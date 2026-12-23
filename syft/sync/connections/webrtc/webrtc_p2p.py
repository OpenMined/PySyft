"""Messages between peers over WebRTC.

``WebRTCP2PConnection`` keeps the queues on disk, sends receipts and resends
what the peer has not confirmed. The ``PeerConnections`` under it only carry
frames: aiortc in production, ``FakePeerConnections`` in tests.
"""

import threading
from collections import defaultdict
from collections.abc import Container
from pathlib import Path
from typing import ClassVar

from pydantic import BaseModel, ConfigDict

from syft.sync.connections.protocols import P2PConnection
from syft.sync.connections.types import MessageKind, RawMessage, SendStatus
from syft.sync.connections.webrtc.message_queue import (
    BYTES_AS_BASE64,
    MessageQueue,
    QueuedMessage,
)
from syft.sync.connections.webrtc.peer_connections import PeerConnections
from syft.sync.connections.webrtc.signaling.signaling import Signaling
from syft.sync.sync.constants import CACHE_DIR

WEBRTC_QUEUES_DIR = "webrtc"
OUTGOING_DIR = "outgoing"
INCOMING_DIR = "incoming"
DELIVERY_TIMEOUT_SECONDS = 30.0


class Frame(BaseModel):
    """What travels over a channel: a message, or the receipt for one."""

    model_config = ConfigDict(frozen=True, **BYTES_AS_BASE64)

    message: QueuedMessage | None = None
    # The msg_id of a message the peer stored.
    receipt: str | None = None


class WebRTCP2PConnection(P2PConnection):
    """Messages over one channel per peer, with a queue per peer and direction.

    ``send`` stores the message in the peer's outgoing queue before sending it,
    so a restart loses nothing, and returns ``QUEUED``. The peer stores it in
    its incoming queue and sends a receipt back. The message then leaves the
    outgoing queue and ``delivered()`` reports it.

    ``AiortcPeerConnections`` calls ``on_open`` and ``on_frame`` from aiortc's
    loop thread, so they and ``send`` hold ``_lock``.
    """

    def __init__(self, email: str, syftbox_folder: Path):
        self.email = email
        self._folder = Path(syftbox_folder) / CACHE_DIR / WEBRTC_QUEUES_DIR
        # Peers whose channel opened and who got every older message again.
        # New messages go straight out only to them, so none overtakes an
        # older one.
        self._caught_up: set[str] = set()
        self._delivered: list[str] = []
        # Reentrant: FakePeerConnections brings the receipt back inside ``send``.
        self._lock = threading.RLock()
        self._receipt_arrived = threading.Condition(self._lock)
        self._peer_connections: PeerConnections | None = None

    def open(self, peer_connections: PeerConnections) -> None:
        """Reach peers through ``peer_connections`` from now on: aiortc, or
        ``FakePeerConnections`` in tests."""
        self._peer_connections = peer_connections
        peer_connections.open(self.email, self.on_open, self.on_frame)

    def connect(self, peer: str) -> None:
        """Open a channel to ``peer``; return once it is open."""
        self._require_open_peer_connections().connect(peer)

    def accept_peers(self, peers: list[str]) -> None:
        self._require_open_peer_connections().accept_peers(peers)

    def maybe_connect_to_peers(self, peers: list[str]) -> None:
        self._require_open_peer_connections().maybe_connect_to_peers(peers)

    def maybe_raise_background_errors(self) -> None:
        self._require_open_peer_connections().maybe_raise_background_errors()

    def _require_open_peer_connections(self) -> PeerConnections:
        """Return the peer connections of this connection.

        Raises:
            ConnectionError: This connection is not open: it never started, or
                a later login of the same email or ``close()`` closed it.
        """
        if self._peer_connections is None:
            raise ConnectionError(
                f"The WebRTC connection of {self.email} is not open. Either "
                "start_connections() did not run, or a later login of "
                f"{self.email} or close() closed it."
            )
        return self._peer_connections

    def close(self) -> None:
        """Close the peer connections. Unconfirmed messages stay in the outgoing
        queues.

        Raises:
            ConnectionError: The signaling fails to close. The peer connections
                close all the same.
        """
        with self._lock:
            self._caught_up.clear()
        if self._peer_connections is not None:
            self._peer_connections.close()
            self._peer_connections = None

    def on_open(self, peer: str) -> None:
        """``peer``'s channel opened: send it every message it has not
        confirmed, oldest first. New messages follow them, so none overtakes
        an older one."""
        with self._lock:
            for message in self._outgoing(peer).messages():
                self._send_frame(peer, Frame(message=message))
            self._caught_up.add(peer)

    def send(
        self, peer: str, msg_id: str, data: bytes, kind: MessageKind
    ) -> SendStatus:
        message = QueuedMessage(msg_id=msg_id, kind=kind, data=data)
        # Stored first, and not under the folder lock while it travels:
        # FakePeerConnections brings the receipt back inside this call.
        with self._lock:
            self._outgoing(peer).add(message)
            if peer in self._caught_up:
                self._send_frame(peer, Frame(message=message))
        return SendStatus.QUEUED

    def on_frame(self, peer: str, data: bytes) -> None:
        """Called by the peer connections with each frame from ``peer``."""
        frame = Frame.model_validate_json(data)
        with self._lock:
            if frame.message is not None:
                self._incoming(peer).add(frame.message)
                self._send_frame(peer, Frame(receipt=frame.message.msg_id))
            elif frame.receipt is not None:
                self._delivered += self._outgoing(peer).remove({frame.receipt})
                self._receipt_arrived.notify_all()

    def delivered(self) -> list[str]:
        with self._lock:
            delivered, self._delivered = self._delivered, []
        return delivered

    def wait_for_receipts(self, timeout: float) -> list[str]:
        """Wait up to ``timeout`` seconds until every queued message has a
        receipt from its peer, and return the peers whose queued messages still
        have none."""
        with self._lock:
            self._receipt_arrived.wait_for(self._all_delivered, timeout)
            return self._peers_without_receipts()

    def wait_until_delivered(self, timeout: float = DELIVERY_TIMEOUT_SECONDS) -> None:
        """Wait until every queued message has a receipt from its peer. Raises
        ``TimeoutError`` if some still have none after ``timeout`` seconds."""
        peers_without_receipts = self.wait_for_receipts(timeout)
        if peers_without_receipts:
            raise TimeoutError(
                f"{self.email}: messages to {peers_without_receipts} without a "
                f"receipt after {timeout}s"
            )

    def receive(
        self,
        peer: str,
        kind: MessageKind,
        after: str | None = None,
        max_messages: int | None = None,
        already_received: Container[str] = frozenset(),
        download_folder: Path | None = None,
    ) -> list[RawMessage]:
        """The messages of ``kind`` from ``peer`` in the incoming queue, in the
        order they arrived. ``after`` and ``already_received`` are not needed:
        the queue holds only messages not processed yet. Nothing downloads, so
        ``download_folder`` is not needed either."""
        return [
            RawMessage(sender=peer, msg_id=m.msg_id, kind=m.kind, data=m.data)
            for m in self._incoming(peer).messages(kind, max_messages)
        ]

    def mark_processed(self, message: RawMessage) -> None:
        self.mark_all_processed([message])

    def mark_all_processed(self, messages: list[RawMessage]) -> None:
        """Remove ``messages`` from the incoming queues, one lock per sender."""
        # sender email -> msg_ids processed
        by_sender: dict[str, set[str]] = defaultdict(set)
        for message in messages:
            by_sender[message.sender].add(message.msg_id)
        for sender, msg_ids in by_sender.items():
            self._incoming(sender).remove(msg_ids)

    def _send_frame(self, peer: str, frame: Frame) -> None:
        """Send ``frame`` once ``open`` was called. A message that does not
        arrive stays in the outgoing queue and goes again on ``on_open``."""
        if self._peer_connections is not None:
            self._peer_connections.send(peer, frame.model_dump_json().encode())

    def _all_delivered(self) -> bool:
        return not self._peers_without_receipts()

    def _peers_without_receipts(self) -> list[str]:
        outgoing = self._folder / OUTGOING_DIR
        if not outgoing.exists():
            return []
        return sorted(
            queue_dir.name
            for queue_dir in outgoing.iterdir()
            if queue_dir.is_dir() and not MessageQueue(queue_dir).is_empty()
        )

    def _outgoing(self, peer: str) -> MessageQueue:
        return MessageQueue(self._folder / OUTGOING_DIR / peer)

    def _incoming(self, peer: str) -> MessageQueue:
        return MessageQueue(self._folder / INCOMING_DIR / peer)


class AiortcP2PConnection(WebRTCP2PConnection):
    """A ``WebRTCP2PConnection`` that reaches peers over aiortc, through
    ``signaling``. ``start()`` opens it. It needs the ``webrtc`` extra."""

    # email -> the open connection over aiortc of that email in this process. A
    # second one would listen on the same inbox and answer the same offers.
    _open_connection_by_email: ClassVar[dict[str, "AiortcP2PConnection"]] = {}

    def __init__(self, email: str, syftbox_folder: Path, signaling: Signaling):
        super().__init__(email, syftbox_folder)
        self._signaling = signaling

    def start(self) -> None:
        """Reach peers over aiortc from now on. First close the earlier
        connection of the email in this process, as when a notebook runs a
        login cell again.

        Raises:
            ConnectionError: The signaling of the earlier connection fails to
                close. That connection closes all the same.
        """
        # Imported here: aiortc is in the optional webrtc extra.
        from syft.sync.connections.webrtc.real.aiortc_peer_connections import (
            AiortcPeerConnections,
        )

        if self.email in self._open_connection_by_email:
            self._open_connection_by_email[self.email].close()
            print(f"Closed the earlier WebRTC client of {self.email} in this process.")
        self.open(AiortcPeerConnections(self._signaling))
        self._open_connection_by_email[self.email] = self

    def close(self) -> None:
        if self._open_connection_by_email.get(self.email) is self:
            del self._open_connection_by_email[self.email]
        super().close()

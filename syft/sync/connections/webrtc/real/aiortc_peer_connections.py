"""``PeerConnections`` over aiortc: a loop thread and one data channel per
peer. It only moves frames."""

import asyncio
import logging
import math
import threading
from collections.abc import Awaitable, Callable, Coroutine
from typing import Any

from aiortc import (
    RTCConfiguration,
    RTCDataChannel,
    RTCIceServer,
    RTCPeerConnection,
    RTCSctpTransport,
    RTCSessionDescription,
)

from syft.sync.connections.webrtc.peer_connections import (
    OnFrame,
    OnOpen,
    PeerConnections,
)
from syft.sync.connections.webrtc.signaling.signaling import (
    IceServers,
    SignalHandlers,
    Signaling,
)

logger = logging.getLogger(__name__)

# The round trips of the signaling and the TURN request take seconds each, and
# a connect can make a direct attempt and then an attempt through the relay.
CONNECT_TIMEOUT_SECONDS = 30.0
# How long a direct attempt, with STUN only, may take before the offering side
# tries again through the TURN relay.
DIRECT_CONNECT_TIMEOUT_SECONDS = 10.0
CHANNEL_LABEL = "syft"
# The offering side opens a new peer connection through the relay after this
# part of the lifetime of its TURN credentials.
RECONNECT_LIFETIME_FRACTION = 0.9
# The maximum message size that aiortc advertises. For each 1200-byte SCTP fragment
# that arrives, aiortc's InboundStream.pop_messages scans all earlier fragments of
# the message. Therefore the receive time grows with the square of the message size.
MAX_CHUNK_BYTES = RTCSctpTransport.getCapabilities().maxMessageSize
# The first byte of each chunk tells whether more chunks of the frame follow.
MORE_CHUNKS_MARKER = b"\x00"
LAST_CHUNK_MARKER = b"\x01"
CHUNK_PAYLOAD_BYTES = MAX_CHUNK_BYTES - len(LAST_CHUNK_MARKER)


def split_frame_into_chunks(frame: bytes) -> list[bytes]:
    """Split ``frame`` into chunks of at most ``MAX_CHUNK_BYTES`` each.

    Returns:
        The chunks in order. The last chunk starts with ``LAST_CHUNK_MARKER``, and
        each other chunk starts with ``MORE_CHUNKS_MARKER``. An empty frame gives one
        chunk that holds only ``LAST_CHUNK_MARKER``.
    """
    count = max(1, math.ceil(len(frame) / CHUNK_PAYLOAD_BYTES))
    return [
        (LAST_CHUNK_MARKER if i == count - 1 else MORE_CHUNKS_MARKER)
        + frame[i * CHUNK_PAYLOAD_BYTES : (i + 1) * CHUNK_PAYLOAD_BYTES]
        for i in range(count)
    ]


def listen_failed(listen_task: asyncio.Task) -> bool:
    """Return whether ``listen_task`` ended without listening."""
    if not listen_task.done():
        return False
    return listen_task.cancelled() or listen_task.exception() is not None


class AiortcPeerConnections(PeerConnections):
    """One aiortc peer connection and data channel per peer, and the asyncio
    loop thread that runs them. ``on_open`` and ``on_frame`` run on that
    thread.

    Of two peers, the one with the lower email sends the offer. Each side says
    hello to its peers when it starts to listen, and answers only the offers of its
    peers. The offering side opens a new peer connection before its TURN
    credentials expire. A failure in the background, such as a connect that
    fails or a signaling session that ends, waits until
    ``maybe_raise_background_errors`` raises it.

    A frame can have any size. ``split_frame_into_chunks`` splits it into
    chunks of at most ``MAX_CHUNK_BYTES``, and the peer joins the chunks
    again."""

    # open() sets it.
    email: str

    def __init__(self, signaling: Signaling):
        self.signaling = signaling
        self._on_open: OnOpen | None = None
        self._on_frame: OnFrame | None = None
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_forever, daemon=True)
        # peer email -> its aiortc peer connection
        self._rtc_connections: dict[str, RTCPeerConnection] = {}
        # peer email -> its data channel
        self._channels: dict[str, RTCDataChannel] = {}
        # peer email -> the received chunks of its incomplete frame
        self._partial_frames_by_peer: dict[str, bytearray] = {}
        # The emails of the peers this client exchanges frames with. Syft
        # writes each email in lower case where it reads it, so they compare
        # exactly.
        self._accepted_peers: set[str] = set()
        # peer email -> the task that connects to it after its hello, until the
        # task ends. This dict keeps a strong reference to each task, because
        # asyncio keeps only a weak one.
        self._connect_tasks_by_peer: dict[str, asyncio.Task] = {}
        # peer email -> the task that opens a new connection to it before the
        # TURN credentials expire
        self._reconnect_tasks_by_peer: dict[str, asyncio.Task] = {}
        # peer email -> the session id of its last hello
        self._session_ids_by_peer: dict[str, str] = {}
        # The tasks that say hello, until they end.
        self._hello_tasks: set[asyncio.Task] = set()
        # The task that listens to the signaling. None until the first
        # maybe_connect_to_peers or connect, and again after the session ends.
        self._listen_task: asyncio.Task | None = None
        # The failures in the background that no caller saw yet.
        self._background_errors: list[ConnectionError] = []

    def open(self, email: str, on_open: OnOpen, on_frame: OnFrame) -> None:
        """Start the loop thread.

        The client starts to listen to the signaling at the first
        ``maybe_connect_to_peers`` or ``connect``. Thus no peer sends it an offer
        before ``accept_peers`` gives it its peers.
        """
        self.email = email
        self._on_open = on_open
        self._on_frame = on_frame
        self._thread.name = f"webrtc-{email}"
        self._thread.start()

    def connect(self, peer: str, timeout: float = CONNECT_TIMEOUT_SECONDS) -> None:
        self._run(self._connect(peer), timeout)

    def accept_peers(self, peers: list[str]) -> None:
        """Accept hellos and offers only from ``peers``. This client refuses an
        offer from any other email."""
        self._run(self._accept_peers(peers))

    def maybe_connect_to_peers(self, peers: list[str]) -> None:
        """Listen to the signaling if this client does not listen yet, and
        say hello to each of ``peers`` with no open channel.

        A peer that is online answers the hello, and the two connect. Thus each
        call tries again to connect to the peers that are not connected.
        """
        self._run(self._maybe_connect_to_peers(peers))

    def maybe_raise_background_errors(self) -> None:
        """Raise the failures in the background since the last call, if there
        are any.

        Raises:
            ConnectionError: A connect or a hello failed, a peer refused an
                offer, an answer failed, or the signaling session ended.
        """
        self._run(self._maybe_raise_background_errors())

    def send(self, peer: str, frame: bytes) -> None:
        """Works from any thread; the frame goes out on the loop thread."""
        self._loop.call_soon_threadsafe(self._send_on_loop, peer, frame)

    def close(self) -> None:
        """Close the signaling and each peer connection, then stop the loop.

        Raises:
            ConnectionError: The signaling fails to close. The peer connections
                and the loop close all the same.
        """
        try:
            self._run(self._close_signaling_and_rtc_connections())
        finally:
            self._loop.call_soon_threadsafe(self._loop.stop)
            self._thread.join()
            self._loop.close()

    def _run(self, coroutine: Coroutine[Any, Any, Any], timeout: float | None = None):
        """Run ``coroutine`` on the loop thread and wait for its result."""
        future = asyncio.run_coroutine_threadsafe(coroutine, self._loop)
        try:
            return future.result(timeout)
        finally:
            future.cancel()

    def _send_on_loop(self, peer: str, frame: bytes) -> None:
        """Dropped when ``peer`` has no open channel; an unconfirmed message
        stays queued and goes again on the next ``on_open``."""
        if self._has_open_channel(peer):
            # The channel is ordered, and this call sends all chunks of the
            # frame. Therefore the chunks of two frames do not mix.
            for chunk in split_frame_into_chunks(frame):
                self._channels[peer].send(chunk)

    def _has_open_channel(self, peer: str) -> bool:
        channel = self._channels.get(peer)
        return channel is not None and channel.readyState == "open"

    async def _accept_peers(self, peers: list[str]) -> None:
        self._accepted_peers = set(peers)

    async def _maybe_connect_to_peers(self, peers: list[str]) -> None:
        await self._maybe_listen_in_background()
        unconnected = [peer for peer in peers if not self._has_open_channel(peer)]
        if unconnected:
            self._start_hello(unconnected)

    async def _maybe_raise_background_errors(self) -> None:
        if self._background_errors:
            errors, self._background_errors = self._background_errors, []
            reasons = "; ".join(str(error) for error in errors)
            raise ConnectionError(
                f"WebRTC failed in the background: {reasons}"
            ) from errors[0]

    def _on_hello(self, peer: str, session_id: str) -> None:
        """Connect to a peer that said hello: offer, or say hello back so that
        the peer offers."""
        if peer not in self._accepted_peers:
            return
        last_session_id = self._session_ids_by_peer.get(peer)
        self._session_ids_by_peer[peer] = session_id
        # The peer says hello again at each maybe_connect_to_peers. A hello in
        # the same session to an open channel needs nothing.
        if self._has_open_channel(peer) and session_id == last_session_id:
            return
        if self._sends_offer_to(peer):
            self._maybe_start_connect(peer, self._connect)
        else:
            self._start_hello([peer])

    def _sends_offer_to(self, peer: str) -> bool:
        return self.email < peer

    def _maybe_start_connect(
        self, peer: str, connect: Callable[[str], Awaitable[None]]
    ) -> None:
        """Run ``connect(peer)`` in the background, unless a connect to
        ``peer`` is on the way."""
        if peer not in self._connect_tasks_by_peer:
            task = asyncio.create_task(
                asyncio.wait_for(connect(peer), CONNECT_TIMEOUT_SECONDS)
            )
            self._connect_tasks_by_peer[peer] = task
            task.add_done_callback(lambda _: self._connect_tasks_by_peer.pop(peer))
            task.add_done_callback(
                lambda done: self._maybe_report_failed_connect(done, peer)
            )

    def _maybe_report_failed_connect(
        self, connect_task: asyncio.Task, peer: str
    ) -> None:
        """Keep the reason for ``maybe_raise_background_errors`` if
        ``connect_task`` failed. The next hello of the peer starts a new
        connection."""
        if connect_task.cancelled() or connect_task.exception() is None:
            return
        error = ConnectionError(
            f"Could not connect to {peer}: {connect_task.exception()!r}"
        )
        self._background_errors.append(error)

    def _start_hello(self, peers: list[str]) -> None:
        task = asyncio.create_task(self._say_hello(peers))
        self._hello_tasks.add(task)
        task.add_done_callback(self._hello_tasks.discard)

    async def _say_hello(self, peers: list[str]) -> None:
        try:
            await self.signaling.say_hello(self.email, peers)
        except ConnectionError as err:
            error = ConnectionError(f"Could not say hello: {err}")
            self._background_errors.append(error)

    def _on_signaling_closed(self, error: ConnectionError) -> None:
        self._background_errors.append(error)
        # The next maybe_connect_to_peers or connect listens again.
        self._listen_task = None

    def _on_answer_failed(self, error: ConnectionError) -> None:
        self._background_errors.append(error)

    async def _maybe_listen_in_background(self) -> None:
        """Listen to the signaling, if this client does not listen yet."""
        # A task, so that two calls at the same time share one listen. With
        # the shield, a cancelled caller does not cancel the shared task.
        if self._listen_task is None or listen_failed(self._listen_task):
            handlers = SignalHandlers(
                on_offer=self._answer,
                on_hello=self._on_hello,
                on_closed=self._on_signaling_closed,
                on_answer_failed=self._on_answer_failed,
            )
            self._listen_task = asyncio.ensure_future(
                self.signaling.listen_in_background(self.email, handlers)
            )
        await asyncio.shield(self._listen_task)

    async def _connect(self, peer: str) -> None:
        """Connect to ``peer`` directly, with STUN only. If no channel opens in
        time, connect again through the TURN relay of the signaling. TURN on
        the offering side alone is enough to relay.

        Raises:
            ConnectionError: No direct channel opens in time, and the
                signaling has no TURN relay.
        """
        await self._maybe_listen_in_background()
        try:
            await asyncio.wait_for(
                self._connect_once(peer, relay=False), DIRECT_CONNECT_TIMEOUT_SECONDS
            )
        except TimeoutError as err:
            if not self.signaling.has_relay():
                raise ConnectionError(
                    f"No direct channel to {peer} opened in "
                    f"{DIRECT_CONNECT_TIMEOUT_SECONDS} s, and the TURN relay is "
                    "off. To connect through the relay, log in with "
                    "use_webrtc_turn_relay=True."
                ) from err
            logger.info(
                "No direct channel to %s opened in %s s; trying the TURN relay",
                peer,
                DIRECT_CONNECT_TIMEOUT_SECONDS,
            )
            await self._connect_through_relay(peer)
        else:
            logger.info("Connected to %s directly", peer)

    async def _connect_through_relay(self, peer: str) -> None:
        """Connect to ``peer`` through the TURN relay of the signaling."""
        await self._maybe_listen_in_background()
        await self._connect_once(peer, relay=True)
        logger.info("Connected to %s with the TURN relay", peer)

    async def _connect_once(self, peer: str, relay: bool) -> None:
        """Offer a new peer connection to ``peer``, and wait until its channel
        opens. With ``relay``, the connection also gets TURN servers."""
        ice_server_set = await self.signaling.fetch_ice_servers(self.email, relay)
        rtc = await self._new_rtc_connection(peer, ice_server_set.servers)
        channel = rtc.createDataChannel(CHANNEL_LABEL)
        self._use_channel(peer, channel)
        opened = asyncio.Event()

        @channel.on("open")
        def on_open() -> None:
            self._on_open(peer)
            opened.set()

        await rtc.setLocalDescription(await rtc.createOffer())
        offer = rtc.localDescription.sdp
        answer = await self.signaling.offer(self.email, peer, offer)
        await rtc.setRemoteDescription(RTCSessionDescription(answer, "answer"))
        await opened.wait()
        # The new connection replaces the old one, and so its reconnect.
        if peer in self._reconnect_tasks_by_peer:
            self._reconnect_tasks_by_peer.pop(peer).cancel()
        if ice_server_set.lifetime_seconds is not None:
            self._schedule_reconnect(peer, ice_server_set.lifetime_seconds)

    def _schedule_reconnect(self, peer: str, lifetime_seconds: float) -> None:
        """Open a new connection to ``peer`` before the TURN credentials of
        this one expire."""
        delay = lifetime_seconds * RECONNECT_LIFETIME_FRACTION
        self._reconnect_tasks_by_peer[peer] = asyncio.create_task(
            self._reconnect_before_credentials_expire(peer, delay)
        )

    async def _reconnect_before_credentials_expire(
        self, peer: str, delay: float
    ) -> None:
        await asyncio.sleep(delay)
        # The connect schedules the next reconnect; this task is no longer it.
        self._reconnect_tasks_by_peer.pop(peer)
        # Only a relayed connection has credentials that expire, so the direct
        # path failed before.
        self._maybe_start_connect(peer, self._connect_through_relay)

    async def _answer(self, sender: str, offer: str) -> str:
        """Answer the offer of ``sender``, and return the answer.

        Raises:
            ConnectionRefusedError: ``sender`` is not a peer of this client.
        """
        if sender not in self._accepted_peers:
            raise ConnectionRefusedError(f"{sender} is not a peer of {self.email}")
        # The offering side adds the relay when a direct path fails.
        ice_server_set = await self.signaling.fetch_ice_servers(self.email, relay=False)
        rtc = await self._new_rtc_connection(sender, ice_server_set.servers)

        # aiortc hands over the channel already open.
        @rtc.on("datachannel")
        def on_datachannel(channel: RTCDataChannel) -> None:
            self._use_channel(sender, channel)
            self._on_open(sender)

        await rtc.setRemoteDescription(RTCSessionDescription(offer, "offer"))
        await rtc.setLocalDescription(await rtc.createAnswer())
        return rtc.localDescription.sdp

    async def _new_rtc_connection(
        self, peer: str, ice_servers: IceServers
    ) -> RTCPeerConnection:
        """An aiortc peer connection to ``peer``, in place of any older one.

        Each one gets new ICE servers, because TURN credentials expire.
        """
        old = self._rtc_connections.pop(peer, None)
        if old is not None:
            await old.close()
        configuration = RTCConfiguration(
            iceServers=[RTCIceServer(**server) for server in ice_servers]
        )
        self._rtc_connections[peer] = RTCPeerConnection(configuration)
        return self._rtc_connections[peer]

    def _use_channel(self, peer: str, channel: RTCDataChannel) -> None:
        self._channels[peer] = channel
        # The last chunk of an incomplete frame from the old channel never arrives.
        self._partial_frames_by_peer[peer] = bytearray()
        channel.on("message", lambda chunk: self._handle_chunk(peer, chunk))

    def _handle_chunk(self, peer: str, chunk: bytes) -> None:
        """Add ``chunk`` to the incomplete frame of ``peer``.

        After the last chunk, give the complete frame to ``on_frame``. A chunk
        that starts with neither ``MORE_CHUNKS_MARKER`` nor
        ``LAST_CHUNK_MARKER`` is dropped, with the incomplete frame before it.
        """
        marker, payload = chunk[:1], chunk[1:]
        if marker not in (MORE_CHUNKS_MARKER, LAST_CHUNK_MARKER):
            # Logged, not raised: raised here it would close the connection
            # inside aiortc.
            logger.error(
                "Dropped a chunk from %s that starts with %r, and the "
                "incomplete frame before it",
                peer,
                marker,
            )
            self._partial_frames_by_peer[peer] = bytearray()
            return
        self._partial_frames_by_peer[peer] += payload
        if marker == LAST_CHUNK_MARKER:
            frame = bytes(self._partial_frames_by_peer[peer])
            self._partial_frames_by_peer[peer] = bytearray()
            self._handle_frame(peer, frame)

    def _handle_frame(self, peer: str, frame: bytes) -> None:
        # Logged, not raised: raised here it would end up inside aiortc.
        try:
            self._on_frame(peer, frame)
        except Exception:
            logger.exception("Dropped a WebRTC frame from %s", peer)

    async def _close_signaling_and_rtc_connections(self) -> None:
        tasks = [
            *self._connect_tasks_by_peer.values(),
            *self._reconnect_tasks_by_peer.values(),
            *self._hello_tasks,
        ]
        for task in tasks:
            task.cancel()
        try:
            await self._close_signaling()
        finally:
            await self._close_rtc_connections()

    async def _close_signaling(self) -> None:
        if self._listen_task is None:
            return
        # A listen on the way opens its stream before it waits for the first
        # event, so cancelling it could leave the stream open.
        await asyncio.wait([self._listen_task])
        if not listen_failed(self._listen_task):
            await self.signaling.close(self.email)

    async def _close_rtc_connections(self) -> None:
        await asyncio.gather(*(c.close() for c in self._rtc_connections.values()))
        self._rtc_connections.clear()
        self._channels.clear()
        self._partial_frames_by_peer.clear()

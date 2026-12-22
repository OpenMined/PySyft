"""Two WebRTCP2PConnections over a real aiortc channel on this machine."""

import asyncio
import logging
import os
import queue
import threading
import time
from typing import Any

import aioice.ice
import pytest
from aioice.ice import StunProtocol
from aiortc import RTCDataChannel, RTCSctpTransport

from syft.sync.connections.types import MessageKind
from syft.sync.connections.webrtc.real.aiortc_peer_connections import (
    MORE_CHUNKS_MARKER,
    AiortcPeerConnections,
)
from syft.sync.connections.webrtc.signaling.local_signaling import LocalSignaling
from syft.sync.connections.webrtc.signaling.signaling import IceServerSet
from syft.sync.connections.webrtc.webrtc_p2p import (
    AiortcP2PConnection,
    WebRTCP2PConnection,
)
from tests.integration.webrtc.utils import accept_and_connect_to_peers

DO = "do@example.com"
DS = "ds@example.com"
PROPOSAL = MessageKind.PROPOSED_CHANGES
EVENTS = MessageKind.FILE_EVENTS
SLOW_LISTEN_SECONDS = 1.0
CONNECT_WAIT_SECONDS = 10
BACKGROUND_ERROR_POLL_SECONDS = 0.1
AIORTC_LOGGER = "syft.sync.connections.webrtc.real.aiortc_peer_connections"
SHORT_LIFETIME_SECONDS = 1.0
SHORT_DIRECT_CONNECT_TIMEOUT_SECONDS = 1.0
# Long enough for a reconnect after SHORT_LIFETIME_SECONDS to start.
RECONNECT_WAIT_SECONDS = 2 * SHORT_LIFETIME_SECONDS
# aioice closes a connection after 6 failed consent checks, 5 s apart. Each
# check waits 0.5 s for its response.
FAST_CONSENT_INTERVAL_SECONDS = 0.1
FAST_CONSENT_FAILURES = 2
# Time for the consent checks to fail, and for both channels to close.
CHANNEL_END_SECONDS = 3


class SlowSignaling(LocalSignaling):
    """LocalSignaling whose listen_in_background takes a while, as a slow
    server does."""

    async def listen_in_background(self, *args: Any) -> None:
        await asyncio.sleep(SLOW_LISTEN_SECONDS)
        await super().listen_in_background(*args)


class ListenThenWaitSignaling(LocalSignaling):
    """LocalSignaling that, like FirebaseSignaling, listens at once and then
    waits a while for the first event. It records each close."""

    def __init__(self):
        super().__init__()
        self.closed_emails: list[str] = []

    async def listen_in_background(self, *args: Any) -> None:
        await super().listen_in_background(*args)
        await asyncio.sleep(SLOW_LISTEN_SECONDS)

    async def close(self, email: str) -> None:
        self.closed_emails.append(email)
        await super().close(email)


class MalformedTurnSignaling(LocalSignaling):
    """LocalSignaling whose ICE servers for DO come back malformed, as from a
    TURN function with a bug."""

    async def fetch_ice_servers(self, email: str, relay: bool) -> IceServerSet:
        if email == DO:
            raise KeyError("ice_servers")
        return await super().fetch_ice_servers(email, relay)


class CountingSignaling(LocalSignaling):
    """LocalSignaling that counts the requests for ICE servers."""

    def __init__(self):
        super().__init__()
        self.ice_server_request_count = 0

    async def fetch_ice_servers(self, email: str, relay: bool) -> IceServerSet:
        self.ice_server_request_count += 1
        return await super().fetch_ice_servers(email, relay)


class FailingCloseSignaling(LocalSignaling):
    """LocalSignaling whose close fails, as Firebase does when it cannot be
    reached."""

    async def close(self, email: str) -> None:
        await super().close(email)
        raise ConnectionError("Firebase cannot be reached")


class RecordingSignaling(LocalSignaling):
    """LocalSignaling that records the sender of each offer, and each hello."""

    def __init__(self):
        super().__init__()
        self.offerers: list[str] = []
        self.hellos: list[tuple[str, str]] = []

    async def say_hello(self, email: str, peers: list[str]) -> None:
        self.hellos.extend((email, peer) for peer in peers)
        await super().say_hello(email, peers)

    async def offer(self, sender: str, receiver: str, sdp: str) -> str:
        self.offerers.append(sender)
        return await super().offer(sender, receiver, sdp)


class ExpiringSignaling(LocalSignaling):
    """LocalSignaling whose ICE servers expire after a moment."""

    async def fetch_ice_servers(self, email: str, relay: bool) -> IceServerSet:
        return IceServerSet([], SHORT_LIFETIME_SECONDS)


class RelaySignaling(LocalSignaling):
    """LocalSignaling with a TURN relay. It never delivers the first offer, as
    when no direct path opens, and records the relay flag of each request for
    ICE servers."""

    def __init__(self):
        super().__init__()
        self.ice_server_requests: list[tuple[str, bool]] = []
        self.dropped_first_offer = False

    def has_relay(self) -> bool:
        return True

    async def fetch_ice_servers(self, email: str, relay: bool) -> IceServerSet:
        self.ice_server_requests.append((email, relay))
        return await super().fetch_ice_servers(email, relay)

    async def offer(self, sender: str, receiver: str, sdp: str) -> str:
        if not self.dropped_first_offer:
            self.dropped_first_offer = True
            await asyncio.Event().wait()
        return await super().offer(sender, receiver, sdp)


class DirectOnlySignaling(RelaySignaling):
    """RelaySignaling with no TURN relay."""

    def has_relay(self) -> bool:
        return False


class ExpiringRelaySignaling(RelaySignaling):
    """RelaySignaling whose TURN credentials expire after a moment."""

    async def fetch_ice_servers(self, email: str, relay: bool) -> IceServerSet:
        ice_server_set = await super().fetch_ice_servers(email, relay)
        lifetime_seconds = SHORT_LIFETIME_SECONDS if relay else None
        return IceServerSet(ice_server_set.servers, lifetime_seconds)


class Network:
    """Drops every ICE packet in this process while ``down`` is True, as a
    lost network does. The signaling still works."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch):
        self.down = False
        send_stun, send_data = StunProtocol.send_stun, StunProtocol.send_data

        def maybe_send_stun(protocol: StunProtocol, *args: Any) -> None:
            if not self.down:
                send_stun(protocol, *args)

        async def maybe_send_data(protocol: StunProtocol, *args: Any) -> None:
            if not self.down:
                await send_data(protocol, *args)

        monkeypatch.setattr(StunProtocol, "send_stun", maybe_send_stun)
        monkeypatch.setattr(StunProtocol, "send_data", maybe_send_data)


def ignore(*args: object) -> None:
    pass


async def send_raw_chunks(
    connections: AiortcPeerConnections, peer: str, chunks: list[bytes]
) -> None:
    """Send ``chunks`` on the channel to ``peer`` as they are, as a peer
    with a bug does."""
    for chunk in chunks:
        connections._channels[peer].send(chunk)


@pytest.fixture
def open_pair(tmp_path):
    """Both open, not connected yet."""
    do = WebRTCP2PConnection(DO, tmp_path / "do")
    ds = WebRTCP2PConnection(DS, tmp_path / "ds")
    signaling = LocalSignaling()
    do.open(AiortcPeerConnections(signaling))
    ds.open(AiortcPeerConnections(signaling))
    accept_and_connect_to_peers(do, [DS])
    yield do, ds
    do.close()
    ds.close()


def msg_ids(messages) -> list[str]:
    return [m.msg_id for m in messages]


def test_messages_go_both_ways_and_receipts_come_back(open_pair):
    do, ds = open_pair
    ds.connect(DO)

    ds.send(DO, "proposal", b"job", PROPOSAL)
    do.send(DS, "events", b"result", EVENTS)
    ds.wait_until_delivered()
    do.wait_until_delivered()

    assert msg_ids(do.receive(DS, PROPOSAL)) == ["proposal"]
    assert msg_ids(ds.receive(DO, EVENTS)) == ["events"]
    assert ds.delivered() == ["proposal"]
    assert do.delivered() == ["events"]


def test_messages_sent_before_connect_arrive_in_order(open_pair):
    do, ds = open_pair
    ds.send(DO, "p1", b"", PROPOSAL)
    ds.send(DO, "p2", b"", PROPOSAL)
    do.send(DS, "e1", b"", EVENTS)

    ds.connect(DO)
    ds.send(DO, "p3", b"", PROPOSAL)
    ds.wait_until_delivered()
    do.wait_until_delivered()

    assert msg_ids(do.receive(DS, PROPOSAL)) == ["p1", "p2", "p3"]
    assert msg_ids(ds.receive(DO, EVENTS)) == ["e1"]


def test_large_message_arrives_whole(open_pair):
    do, ds = open_pair
    # Far over the 64 KB max-message-size aiortc advertises.
    data = os.urandom(2_000_000)
    ds.connect(DO)

    ds.send(DO, "big", data, PROPOSAL)
    ds.wait_until_delivered()

    [message] = do.receive(DS, PROPOSAL)
    assert message.data == data


def test_chunks_stay_within_max_chunk_size(open_pair, monkeypatch):
    # The aiortc receiver needs quadratic time for a message above the maximum size.
    sizes: list[int] = []
    send = RTCDataChannel.send

    def recording_send(channel: RTCDataChannel, data: bytes) -> None:
        sizes.append(len(data))
        send(channel, data)

    monkeypatch.setattr(RTCDataChannel, "send", recording_send)
    _, ds = open_pair
    ds.connect(DO)

    ds.send(DO, "big", os.urandom(1_000_000), PROPOSAL)
    ds.wait_until_delivered()

    assert max(sizes) <= RTCSctpTransport.getCapabilities().maxMessageSize


def test_do_refuses_offer_from_unaccepted_peer(open_pair):
    do, ds = open_pair
    do.accept_peers([])

    with pytest.raises(ConnectionRefusedError):
        ds.connect(DO)


def test_timed_out_connect_does_not_break_later_connects():
    ds = AiortcPeerConnections(SlowSignaling())
    ds.open(DS, lambda peer: None, lambda peer, frame: None)
    try:
        with pytest.raises(TimeoutError):
            ds.connect(DO, timeout=SLOW_LISTEN_SECONDS / 10)

        ds.maybe_connect_to_peers([])
    finally:
        ds.close()


def test_each_peer_connection_gets_new_ice_servers(tmp_path):
    signaling = CountingSignaling()
    do = WebRTCP2PConnection(DO, tmp_path / "do")
    ds = WebRTCP2PConnection(DS, tmp_path / "ds")
    do.open(AiortcPeerConnections(signaling))
    ds.open(AiortcPeerConnections(signaling))
    try:
        accept_and_connect_to_peers(do, [DS])
        ds.connect(DO)
        ds.connect(DO)

        # Each connect makes a new peer connection on each side.
        assert signaling.ice_server_request_count == 4
    finally:
        do.close()
        ds.close()


def test_close_stops_loop_when_signaling_close_fails():
    peer_connections = AiortcPeerConnections(FailingCloseSignaling())
    peer_connections.open(DO, lambda peer: None, lambda peer, frame: None)
    accept_and_connect_to_peers(peer_connections, [DS])

    with pytest.raises(ConnectionError, match="Firebase cannot be reached"):
        peer_connections.close()

    assert not peer_connections._thread.is_alive()


def test_lower_email_sends_offer_after_hellos():
    signaling = RecordingSignaling()
    do = AiortcPeerConnections(signaling)
    ds = AiortcPeerConnections(signaling)
    ds_opened = threading.Event()
    do.open(DO, ignore, ignore)
    ds.open(DS, lambda peer: ds_opened.set(), ignore)
    try:
        accept_and_connect_to_peers(do, [DS])
        accept_and_connect_to_peers(ds, [DO])

        assert ds_opened.wait(CONNECT_WAIT_SECONDS)
        assert signaling.offerers == [min(DO, DS)]
    finally:
        do.close()
        ds.close()


def test_offering_side_connects_again_before_credentials_expire():
    signaling = ExpiringSignaling()
    do = AiortcPeerConnections(signaling)
    ds = AiortcPeerConnections(signaling)
    opened_on_ds: queue.Queue[str] = queue.Queue()
    do.open(DO, ignore, ignore)
    ds.open(DS, opened_on_ds.put, ignore)
    try:
        accept_and_connect_to_peers(do, [DS])
        accept_and_connect_to_peers(ds, [DO])

        assert opened_on_ds.get(timeout=CONNECT_WAIT_SECONDS) == DO
        assert opened_on_ds.get(timeout=CONNECT_WAIT_SECONDS) == DO
    finally:
        do.close()
        ds.close()


def test_restarted_peer_gets_new_channel():
    signaling = LocalSignaling()
    do = AiortcPeerConnections(signaling)
    first_ds = AiortcPeerConnections(signaling)
    first_opened, second_opened = threading.Event(), threading.Event()
    do.open(DO, ignore, ignore)
    first_ds.open(DS, lambda peer: first_opened.set(), ignore)
    accept_and_connect_to_peers(do, [DS])
    accept_and_connect_to_peers(first_ds, [DO])
    assert first_opened.wait(CONNECT_WAIT_SECONDS)
    first_ds.close()
    second_ds = AiortcPeerConnections(signaling)
    second_ds.open(DS, lambda peer: second_opened.set(), ignore)
    try:
        accept_and_connect_to_peers(second_ds, [DO])

        assert second_opened.wait(CONNECT_WAIT_SECONDS)
    finally:
        do.close()
        second_ds.close()


def test_lost_channel_opens_again_at_next_connect_to_peers(monkeypatch):
    network = Network(monkeypatch)
    monkeypatch.setattr(aioice.ice, "CONSENT_INTERVAL", FAST_CONSENT_INTERVAL_SECONDS)
    monkeypatch.setattr(aioice.ice, "CONSENT_FAILURES", FAST_CONSENT_FAILURES)
    signaling = LocalSignaling()
    do = AiortcPeerConnections(signaling)
    ds = AiortcPeerConnections(signaling)
    opened_on_ds: queue.Queue[str] = queue.Queue()
    frames_on_do: queue.Queue[tuple[str, bytes]] = queue.Queue()
    do.open(DO, ignore, lambda *frame: frames_on_do.put(frame))
    ds.open(DS, opened_on_ds.put, ignore)
    try:
        accept_and_connect_to_peers(do, [DS])
        accept_and_connect_to_peers(ds, [DO])
        assert opened_on_ds.get(timeout=CONNECT_WAIT_SECONDS) == DO
        network.down = True
        time.sleep(CHANNEL_END_SECONDS)
        network.down = False

        # The next sync of each side connects to its peers again.
        accept_and_connect_to_peers(do, [DS])
        accept_and_connect_to_peers(ds, [DO])

        assert opened_on_ds.get(timeout=CONNECT_WAIT_SECONDS) == DO
        ds.send(DO, b"hello")
        assert frames_on_do.get(timeout=CONNECT_WAIT_SECONDS) == (DS, b"hello")
    finally:
        do.close()
        ds.close()


def test_connected_peer_gets_no_hello_on_connect_to_peers():
    signaling = RecordingSignaling()
    do = AiortcPeerConnections(signaling)
    ds = AiortcPeerConnections(signaling)
    do_opened, ds_opened = threading.Event(), threading.Event()
    do.open(DO, lambda peer: do_opened.set(), ignore)
    ds.open(DS, lambda peer: ds_opened.set(), ignore)
    try:
        accept_and_connect_to_peers(do, [DS])
        accept_and_connect_to_peers(ds, [DO])
        assert do_opened.wait(CONNECT_WAIT_SECONDS) and ds_opened.wait(
            CONNECT_WAIT_SECONDS
        )
        signaling.hellos.clear()

        accept_and_connect_to_peers(do, [DS])
        accept_and_connect_to_peers(ds, [DO])

        assert signaling.hellos == []
    finally:
        do.close()
        ds.close()


def test_connect_tries_relay_when_direct_attempt_does_not_open(monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger=AIORTC_LOGGER)
    monkeypatch.setattr(
        "syft.sync.connections.webrtc.real.aiortc_peer_connections."
        "DIRECT_CONNECT_TIMEOUT_SECONDS",
        SHORT_DIRECT_CONNECT_TIMEOUT_SECONDS,
    )
    signaling = RelaySignaling()
    do = AiortcPeerConnections(signaling)
    ds = AiortcPeerConnections(signaling)
    opened_on_do: queue.Queue[str] = queue.Queue()
    do.open(DO, opened_on_do.put, ignore)
    ds.open(DS, ignore, ignore)
    try:
        do.accept_peers([DS])
        do.maybe_connect_to_peers([])
        ds.accept_peers([DO])

        ds.connect(DO)

        assert opened_on_do.get(timeout=CONNECT_WAIT_SECONDS) == DS
        relay_flags_of_ds = [
            relay for email, relay in signaling.ice_server_requests if email == DS
        ]
        assert relay_flags_of_ds == [False, True]
        # The answering side asks for no relay, though its signaling has one.
        relay_flags_of_do = [
            relay for email, relay in signaling.ice_server_requests if email == DO
        ]
        assert relay_flags_of_do == [False]
        assert f"Connected to {DO} with the TURN relay" in caplog.text
    finally:
        do.close()
        ds.close()


def test_reconnect_before_credentials_expire_skips_direct_attempt(monkeypatch):
    monkeypatch.setattr(
        "syft.sync.connections.webrtc.real.aiortc_peer_connections."
        "DIRECT_CONNECT_TIMEOUT_SECONDS",
        SHORT_DIRECT_CONNECT_TIMEOUT_SECONDS,
    )
    signaling = ExpiringRelaySignaling()
    do = AiortcPeerConnections(signaling)
    ds = AiortcPeerConnections(signaling)
    opened_on_do: queue.Queue[str] = queue.Queue()
    do.open(DO, opened_on_do.put, ignore)
    ds.open(DS, ignore, ignore)
    try:
        do.accept_peers([DS])
        do.maybe_connect_to_peers([])
        ds.accept_peers([DO])

        ds.connect(DO)

        assert opened_on_do.get(timeout=CONNECT_WAIT_SECONDS) == DS
        assert opened_on_do.get(timeout=CONNECT_WAIT_SECONDS) == DS
        relay_flags_of_ds = [
            relay for email, relay in signaling.ice_server_requests if email == DS
        ]
        assert relay_flags_of_ds[:3] == [False, True, True]
    finally:
        do.close()
        ds.close()


def test_direct_connect_without_relay_names_relay_flag(monkeypatch):
    monkeypatch.setattr(
        "syft.sync.connections.webrtc.real.aiortc_peer_connections."
        "DIRECT_CONNECT_TIMEOUT_SECONDS",
        SHORT_DIRECT_CONNECT_TIMEOUT_SECONDS,
    )
    signaling = DirectOnlySignaling()
    do = AiortcPeerConnections(signaling)
    ds = AiortcPeerConnections(signaling)
    do.open(DO, ignore, ignore)
    ds.open(DS, ignore, ignore)
    try:
        do.accept_peers([DS])
        do.maybe_connect_to_peers([])
        ds.accept_peers([DO])

        with pytest.raises(
            ConnectionError, match="log in with use_webrtc_turn_relay=True"
        ):
            ds.connect(DO)
    finally:
        do.close()
        ds.close()


def test_bad_chunk_drops_incomplete_frame_and_keeps_channel():
    signaling = LocalSignaling()
    do = AiortcPeerConnections(signaling)
    ds = AiortcPeerConnections(signaling)
    opened_on_ds: queue.Queue[str] = queue.Queue()
    frames_on_do: queue.Queue[tuple[str, bytes]] = queue.Queue()
    do.open(DO, ignore, lambda *frame: frames_on_do.put(frame))
    ds.open(DS, opened_on_ds.put, ignore)
    try:
        accept_and_connect_to_peers(do, [DS])
        accept_and_connect_to_peers(ds, [DO])
        assert opened_on_ds.get(timeout=CONNECT_WAIT_SECONDS) == DO

        ds._run(send_raw_chunks(ds, DO, [MORE_CHUNKS_MARKER + b"partial", b"\x07bad"]))
        ds.send(DO, b"hello")

        assert frames_on_do.get(timeout=CONNECT_WAIT_SECONDS) == (DS, b"hello")
    finally:
        do.close()
        ds.close()


def test_direct_connect_cancels_reconnect_of_relayed_connection(monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger=AIORTC_LOGGER)
    monkeypatch.setattr(
        "syft.sync.connections.webrtc.real.aiortc_peer_connections."
        "DIRECT_CONNECT_TIMEOUT_SECONDS",
        SHORT_DIRECT_CONNECT_TIMEOUT_SECONDS,
    )
    signaling = ExpiringRelaySignaling()
    do = AiortcPeerConnections(signaling)
    ds = AiortcPeerConnections(signaling)
    do.open(DO, ignore, ignore)
    ds.open(DS, ignore, ignore)
    try:
        do.accept_peers([DS])
        do.maybe_connect_to_peers([])
        ds.accept_peers([DO])
        ds.connect(DO)

        # Only the first offer is dropped, so this one connects directly.
        ds.connect(DO)
        time.sleep(RECONNECT_WAIT_SECONDS)

        relay_flags_of_ds = [
            relay for email, relay in signaling.ice_server_requests if email == DS
        ]
        assert relay_flags_of_ds == [False, True, False]
        assert f"Connected to {DO} directly" in caplog.text
    finally:
        do.close()
        ds.close()


def test_second_connection_of_email_closes_first(tmp_path, capsys):
    signaling = LocalSignaling()
    first = AiortcP2PConnection(DO, tmp_path / "first", signaling)
    first.start()
    second = AiortcP2PConnection(DO, tmp_path / "second", signaling)
    second.start()
    try:
        with pytest.raises(ConnectionError, match="not open"):
            first.accept_peers([DS])
        assert f"Closed the earlier WebRTC client of {DO}" in capsys.readouterr().out
    finally:
        first.close()
        second.close()


def test_close_during_first_listen_closes_signaling():
    signaling = ListenThenWaitSignaling()
    ds = AiortcPeerConnections(signaling)
    ds.open(DS, ignore, ignore)
    with pytest.raises(TimeoutError):
        ds.connect(DO, timeout=SLOW_LISTEN_SECONDS / 10)

    ds.close()

    assert signaling.closed_emails == [DS]


def test_unexpected_connect_failure_reaches_background_errors():
    signaling = MalformedTurnSignaling()
    do = AiortcPeerConnections(signaling)
    ds = AiortcPeerConnections(signaling)
    do.open(DO, ignore, ignore)
    ds.open(DS, ignore, ignore)
    try:
        accept_and_connect_to_peers(do, [DS])
        accept_and_connect_to_peers(ds, [DO])

        # The failed connect reaches the background errors some loop
        # iterations after fetch_ice_servers raises.
        deadline = time.monotonic() + CONNECT_WAIT_SECONDS
        with pytest.raises(
            ConnectionError, match=f"Could not connect to {DS}: KeyError"
        ):
            while time.monotonic() < deadline:
                do.maybe_raise_background_errors()
                time.sleep(BACKGROUND_ERROR_POLL_SECONDS)
    finally:
        do.close()
        ds.close()

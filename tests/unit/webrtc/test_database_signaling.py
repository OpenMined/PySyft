"""The signals that the Realtime Database client reads from stream events, and
the database keys of emails."""

import asyncio
import threading

import pytest

from syft.sync.connections.webrtc.signaling.signaling import (
    IceServerSet,
    SignalHandlers,
)
from syft.sync.connections.webrtc.firebase.auth import FirebaseSession
from syft.sync.connections.webrtc.firebase.project import (
    PUBLIC_STUN_URL,
    FirebaseProject,
)
from syft.sync.connections.webrtc.webrtc_config import WebRTCConfig
from syft.sync.connections.webrtc.firebase.database import (
    FirebaseDatabaseClient,
    FirebaseStreamEvent,
    email_key,
    email_of_key,
)
from syft.sync.connections.webrtc.firebase.database_signaling import (
    HELLO,
    SESSION_ID_FIELD,
    TYPE_FIELD,
    FirebaseSignaling,
    Signal,
    signals_in_firebase_event,
)

SENDER_KEY = "ds@example,com"
REFUSAL_DELAY_SECONDS = 0.1
HELLO_FIELDS = {TYPE_FIELD: HELLO, SESSION_ID_FIELD: "s1"}


def test_snapshot_holds_every_signal():
    event = FirebaseStreamEvent("put", "/", {SENDER_KEY: {"id1": HELLO_FIELDS}})

    assert signals_in_firebase_event(event) == [Signal(SENDER_KEY, "id1", HELLO_FIELDS)]


def test_put_adds_one_signal():
    event = FirebaseStreamEvent("put", f"/{SENDER_KEY}/id1", HELLO_FIELDS)

    assert signals_in_firebase_event(event) == [Signal(SENDER_KEY, "id1", HELLO_FIELDS)]


def test_patch_adds_signal_at_nested_key():
    event = FirebaseStreamEvent("patch", "/", {f"{SENDER_KEY}/id1": HELLO_FIELDS})

    assert signals_in_firebase_event(event) == [Signal(SENDER_KEY, "id1", HELLO_FIELDS)]


def test_deletion_adds_no_signal():
    assert (
        signals_in_firebase_event(
            FirebaseStreamEvent("put", f"/{SENDER_KEY}/id1", None)
        )
        == []
    )


def test_email_key_writes_dots_as_commas():
    key = email_key("First.Last@Example.com")

    assert key == "first,last@example,com"
    assert email_of_key(key) == "first.last@example.com"


def test_email_with_slash_has_no_key():
    with pytest.raises(ValueError, match="Expected an email"):
        email_key("a/b@example.com")


class StoppedStream:
    def close(self) -> None:
        pass


class RefusingDatabase:
    """A database that refuses the stream a moment after it starts, before its
    first event."""

    def stream(self, path, on_event, on_end):
        refusal = ConnectionError("The database answered 401")
        threading.Timer(REFUSAL_DELAY_SECONDS, on_end, [refusal]).start()
        return StoppedStream()


async def answer_nothing(sender: str, sdp: str) -> str:
    return ""


def ignore(*args: object) -> None:
    pass


def test_failed_listen_does_not_call_on_closed():
    ended: list[ConnectionError] = []

    async def listen() -> None:
        signaling = FirebaseSignaling(RefusingDatabase(), [], None)
        await signaling.listen_in_background(
            "ds@example.com",
            SignalHandlers(answer_nothing, ignore, ended.append, ignore),
        )

    with pytest.raises(ConnectionError, match="401"):
        asyncio.run(listen())
    assert ended == []


STUN_SERVERS = [{"urls": "stun:stun.example.com:3478"}]
TURN_SERVER_SET = IceServerSet(
    [{"urls": "turn:turn.example.com:3478", "username": "u", "credential": "c"}],
    14400.0,
)


class FakeTurnClient:
    """A TURN client that counts its requests for credentials."""

    def __init__(self):
        self.request_count = 0

    async def fetch_ice_servers(self) -> IceServerSet:
        self.request_count += 1
        return TURN_SERVER_SET


def test_direct_ice_servers_hold_only_stun():
    turn_client = FakeTurnClient()
    signaling = FirebaseSignaling(RefusingDatabase(), STUN_SERVERS, turn_client)

    ice_server_set = asyncio.run(
        signaling.fetch_ice_servers("ds@example.com", relay=False)
    )

    assert ice_server_set == IceServerSet(STUN_SERVERS, None)
    assert turn_client.request_count == 0


def test_relay_ice_servers_add_turn_credentials():
    signaling = FirebaseSignaling(RefusingDatabase(), STUN_SERVERS, FakeTurnClient())

    ice_server_set = asyncio.run(
        signaling.fetch_ice_servers("ds@example.com", relay=True)
    )

    expected_servers = [*STUN_SERVERS, *TURN_SERVER_SET.servers]
    assert ice_server_set == IceServerSet(
        expected_servers, TURN_SERVER_SET.lifetime_seconds
    )


def signaling_of_real_project(tmp_path, use_turn_relay: bool) -> FirebaseSignaling:
    """The signaling of a real project, built with no network call."""
    config = WebRTCConfig(firebase_project_id="syft-test", firebase_api_key="k")
    project = FirebaseProject.from_config(config)
    session = FirebaseSession(project, tmp_path / "session.json", "refresh-token")
    database = FirebaseDatabaseClient(project, session)
    return FirebaseSignaling.from_project(project, session, database, use_turn_relay)


def test_signaling_without_turn_relay_has_no_relay(tmp_path):
    assert (
        signaling_of_real_project(tmp_path, use_turn_relay=False).has_relay() is False
    )


def test_signaling_with_turn_relay_has_relay(tmp_path):
    assert signaling_of_real_project(tmp_path, use_turn_relay=True).has_relay() is True


def test_signaling_of_real_project_uses_public_stun(tmp_path):
    signaling = signaling_of_real_project(tmp_path, use_turn_relay=False)

    ice_server_set = asyncio.run(
        signaling.fetch_ice_servers("ds@example.com", relay=False)
    )

    assert ice_server_set == IceServerSet([{"urls": PUBLIC_STUN_URL}], None)


def test_write_below_signal_adds_no_signal():
    hello_type_path = f"{SENDER_KEY}/hello/{TYPE_FIELD}"
    event = FirebaseStreamEvent("patch", "/", {hello_type_path: HELLO})

    assert signals_in_firebase_event(event) == []

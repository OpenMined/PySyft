"""The stream of one Realtime Database node, on the Firebase emulators."""

import queue
import time

import pytest

from syft.sync.connections.webrtc.firebase.database import (
    FirebaseStreamEvent,
    email_key,
)
from syft.sync.connections.webrtc.firebase.database_signaling import (
    HELLO,
    HELLO_SLOT,
    SESSION_ID_FIELD,
    TYPE_FIELD,
    inbox_path,
    sender_signals_path,
)
from tests.integration.webrtc.firebase_emulators import sign_in_database

DO = "do@example.com"
DS = "ds@example.com"
HELLO_FIELDS = {TYPE_FIELD: HELLO, SESSION_ID_FIELD: "s1"}
EVENT_TIMEOUT_SECONDS = 5
# Far below the read timeout of the stream, which a blocked close waits for.
MAX_CLOSE_SECONDS = 5

pytestmark = pytest.mark.usefixtures("firebase_emulators")


def test_stream_delivers_new_signal_and_closes_at_once(tmp_path):
    do = sign_in_database(DO, tmp_path / "do")
    ds = sign_in_database(DS, tmp_path / "ds")
    do.put(f"acl/{email_key(DO)}/{email_key(DS)}", True)
    events: queue.Queue[FirebaseStreamEvent | OSError] = queue.Queue()
    stream = do.stream(inbox_path(DO), events.put, events.put)
    assert events.get(timeout=EVENT_TIMEOUT_SECONDS).data is None

    ds.put(f"{sender_signals_path(DO, DS)}/{HELLO_SLOT}", HELLO_FIELDS)
    added = events.get(timeout=EVENT_TIMEOUT_SECONDS)
    started = time.monotonic()
    stream.close()

    assert added.path == f"/{email_key(DS)}/{HELLO_SLOT}"
    assert added.data == HELLO_FIELDS
    assert time.monotonic() - started < MAX_CLOSE_SECONDS

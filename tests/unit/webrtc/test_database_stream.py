"""How a FirebaseDatabaseStream ends and opens again, with no database behind it."""

import http.client
import queue
import socket
import threading
import time

from syft.sync.connections.exceptions import ConnectionUnavailableError
from syft.sync.connections.webrtc.firebase.database import FirebaseDatabaseStream

PATH = "signal/do@example,com"
END_TIMEOUT_SECONDS = 5
STREAM_URL = "http://127.0.0.1:9/stream.json"
REDIRECT_URL = "http://127.0.0.1:9/redirected.json"
# How long the connect of the redirected stream takes.
REDIRECTED_CONNECT_SECONDS = 0.5


class UnreachableDatabase:
    """A database whose ID token cannot be refreshed."""

    def authenticated_url(self, path: str) -> str:
        raise ConnectionUnavailableError("securetoken.googleapis.com cannot be reached")


class RevokingDatabase:
    """A database that counts the forced refreshes of its ID token."""

    def __init__(self):
        self.expired_token_count = 0

    def authenticated_url(self, path: str) -> str:
        return "http://127.0.0.1:9/unused.json"

    def expire_id_token(self) -> None:
        self.expired_token_count += 1


class PlainDatabase:
    """A database whose stream URL needs no new token."""

    def authenticated_url(self, path: str) -> str:
        return STREAM_URL


class RedirectResponse:
    status = 307

    def getheader(self, name: str) -> str:
        return REDIRECT_URL


class EndedResponse:
    status = 200

    def readline(self) -> bytes:
        return b""


class LinesResponse:
    """A response that reads the given lines, then ends."""

    def __init__(self, lines: list[str]):
        self._lines = [f"{line}\n".encode() for line in lines]

    def readline(self) -> bytes:
        return self._lines.pop(0) if self._lines else b""


class ScriptedStream(FirebaseDatabaseStream):
    """A FirebaseDatabaseStream whose opens return the given responses in order."""

    def __init__(self, responses: list[LinesResponse], *args):
        super().__init__(*args)
        self._responses = responses

    def _open(self):
        return self._responses.pop(0)


def test_stream_reports_unrefreshable_token():
    ends: queue.Queue[OSError] = queue.Queue()
    stream = FirebaseDatabaseStream(UnreachableDatabase(), PATH, print, ends.put)
    stream.start()

    error = ends.get(timeout=END_TIMEOUT_SECONDS)

    assert "cannot be reached" in str(error)


def test_stream_gets_new_token_after_auth_revoked():
    database = RevokingDatabase()
    revoked = LinesResponse(
        ["event: auth_revoked", "data: credential is no longer valid"]
    )
    ends: queue.Queue[OSError] = queue.Queue()
    stream = ScriptedStream(
        [revoked, LinesResponse([])], database, PATH, print, ends.put
    )
    stream.start()

    ends.get(timeout=END_TIMEOUT_SECONDS)

    assert database.expired_token_count == 1


def test_close_during_redirect_stops_stream_thread(monkeypatch):
    in_redirected_request = threading.Event()
    connections = []

    class RedirectingConnection:
        """An HTTPConnection whose first request gets a redirect, and whose
        second takes a while to connect."""

        def __init__(self, netloc: str, timeout: float):
            self.sock = socket.socket()
            self.redirected = bool(connections)
            connections.append(self)

        def request(self, method: str, url: str, headers: dict) -> None:
            if self.redirected:
                in_redirected_request.set()
                time.sleep(REDIRECTED_CONNECT_SECONDS)

        def getresponse(self) -> RedirectResponse | EndedResponse:
            return EndedResponse() if self.redirected else RedirectResponse()

        def close(self) -> None:
            self.sock.close()

    monkeypatch.setattr(http.client, "HTTPConnection", RedirectingConnection)
    stream = FirebaseDatabaseStream(PlainDatabase(), PATH, print, print)
    stream.start()
    assert in_redirected_request.wait(END_TIMEOUT_SECONDS)

    stream.close()

    assert not stream._thread.is_alive()

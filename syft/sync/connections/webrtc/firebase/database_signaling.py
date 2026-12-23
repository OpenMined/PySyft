"""Signaling through the Realtime Database.

A sender writes each offer, answer and refusal at
signal/{receiver}/{sender}/{id}, and its hello at
signal/{receiver}/{sender}/hello, where the next hello replaces it. The rules
in infra/firebase/database.rules.json let it write only if the receiver
accepted it. Each client reads its own node, signal/{me}, as one stream.
"""

import asyncio
import logging
import uuid
from collections.abc import Callable, Coroutine
from dataclasses import dataclass, field
from typing import Any, TypeVar

from syft.sync.connections.exceptions import ConnectionUnavailableError
from syft.sync.connections.webrtc.firebase.auth import FirebaseSession
from syft.sync.connections.webrtc.firebase.database import (
    PATCH_EVENT,
    FirebaseDatabaseClient,
    FirebaseDatabaseStream,
    FirebaseStreamEvent,
    email_key,
    email_of_key,
)
from syft.sync.connections.webrtc.firebase.project import FirebaseProject
from syft.sync.connections.webrtc.firebase.turn import TurnCredentialsClient
from syft.sync.connections.webrtc.signaling.signaling import (
    IceServers,
    IceServerSet,
    SignalHandlers,
    Signaling,
)

logger = logging.getLogger(__name__)

# The fields of a signal, and its types.
TYPE_FIELD = "type"
# The session of the sender of a hello: a new id at each sign-in.
SESSION_ID_FIELD = "session_id"
# The id of the offer that an offer, an answer or a refusal belongs to.
OFFER_ID_FIELD = "offer_id"
SDP_FIELD = "sdp"
REASON_FIELD = "reason"
HELLO = "hello"
OFFER = "offer"
ANSWER = "answer"
REFUSE = "refuse"
# The one child of signal/{receiver}/{sender} that holds the sender's hello.
HELLO_SLOT = "hello"

T = TypeVar("T")


def inbox_path(email: str) -> str:
    """Return the node of the signals to ``email``."""
    return f"signal/{email_key(email)}"


def sender_signals_path(receiver: str, sender: str) -> str:
    """Return the node of the signals from ``sender`` to ``receiver``."""
    return f"{inbox_path(receiver)}/{email_key(sender)}"


@dataclass(frozen=True)
class Signal:
    sender_key: str
    signal_id: str
    fields: dict[str, str]

    @property
    def sender(self) -> str:
        return email_of_key(self.sender_key)


def signals_in_firebase_event(event: FirebaseStreamEvent) -> list[Signal]:
    """Return the signals that ``event`` adds to an inbox; a deletion adds
    none.

    Raises:
        ValueError: The event is not at a level of an inbox.
    """
    if event.kind == PATCH_EVENT:
        changes = [
            (f"{event.path.rstrip('/')}/{key}", value)
            for key, value in event.data.items()
        ]
    else:
        changes = [(event.path, event.data)]
    return [signal for path, value in changes for signal in signals_at(path, value)]


def signals_at(path: str, value: Any) -> list[Signal]:
    """Return the signals in ``value`` at ``path`` of an inbox. A write below a
    signal, such as one field of a hello, gives none."""
    parts = [part for part in path.split("/") if part]
    if value is None:
        return []
    if len(parts) == 2:
        return [Signal(parts[0], parts[1], value)]
    if len(parts) == 1:
        return [
            Signal(parts[0], signal_id, fields)
            for signal_id, fields in value.items()
            if fields is not None
        ]
    if not parts:
        return [
            signal
            for sender_key, signals in value.items()
            for signal in signals_at(sender_key, signals)
        ]
    logger.warning(f"Ignored a write below a signal in an inbox, at {path!r}")
    return []


@dataclass
class SignalingSession:
    """One sign-in of a client to its inbox: from ``listen_in_background``
    until the session ends or closes."""

    email: str
    handlers: SignalHandlers
    # The loop that runs the handlers.
    loop: asyncio.AbstractEventLoop
    # Done when the first event of the stream, what came before, is handled.
    started: asyncio.Future[None]
    # A new id at each sign-in. A peer that sees a new id knows that this
    # client signed in again.
    session_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    # The ids of the signals that this session handled.
    handled_signal_ids: set[str] = field(default_factory=set)
    # True from the start of close(), or once the session ended. An end of the
    # stream is then no error.
    closing_or_ended: bool = False
    # The stream of the inbox, once it is open.
    stream: FirebaseDatabaseStream | None = None


class FirebaseSignaling(Signaling):
    """Sends the signals of one client, and reads its inbox, through the
    Firebase Realtime Database. Signals are the hellos, offers, answers and
    refusals that two peers exchange before a WebRTC channel opens.

    ``listen_in_background`` opens the stream of the inbox, and deletes the
    signals that came before it: no sender waits for them now. Each later
    signal is handled, then deleted; each offer, answer and refusal only once.
    If the stream fails before ``close``, the session ends, and ``on_closed``
    gets the reason.
    """

    def __init__(
        self,
        database: FirebaseDatabaseClient,
        stun_servers: IceServers,
        turn_client: TurnCredentialsClient | None,
    ):
        """``turn_client`` is None when the client uses no TURN relay."""
        self._database = database
        self._stun_servers = stun_servers
        self._turn_client = turn_client
        # The current sign-in to the inbox. None before the first
        # listen_in_background.
        self._signaling_session: SignalingSession | None = None
        # offer id -> the reply of the peer to the offer
        self._pending_replies_by_offer_id: dict[str, asyncio.Future[str]] = {}
        # The tasks that handle signals and answer offers, until they end. This
        # set keeps a strong reference to each task, because asyncio keeps only
        # a weak one.
        self._tasks: set[asyncio.Task] = set()
        # signal type -> the method that handles it
        self._handlers_by_signal_type: dict[str, Callable[[Signal], None]] = {
            HELLO: self._handle_hello,
            OFFER: self._handle_offer,
            ANSWER: self._handle_answer,
            REFUSE: self._handle_refuse,
        }

    @classmethod
    def from_project(
        cls,
        project: FirebaseProject,
        session: FirebaseSession,
        database: FirebaseDatabaseClient,
        use_turn_relay: bool,
    ) -> "FirebaseSignaling":
        """Return the signaling of a client through ``project``, with the STUN
        servers of the project. It has a TURN relay only if ``use_turn_relay`` is
        True and the project has a TURN function."""
        stun_servers = [{"urls": url} for url in project.stun_urls]
        has_turn_function = project.turn_function_url is not None
        turn_client = (
            TurnCredentialsClient(project.turn_function_url, session)
            if has_turn_function and use_turn_relay
            else None
        )
        return cls(database, stun_servers, turn_client)

    async def listen_in_background(self, email: str, handlers: SignalHandlers) -> None:
        """Open the stream of the inbox of ``email``, in a new session.

        Raises:
            ConnectionError: The database refuses the stream, or cannot be
                reached.
        """
        loop = asyncio.get_running_loop()
        self._signaling_session = SignalingSession(
            email, handlers, loop, loop.create_future()
        )
        self._signaling_session.stream = await self._call_database(
            self._database.stream, inbox_path(email), self._on_event, self._on_end
        )
        await self._signaling_session.started

    async def fetch_ice_servers(self, email: str, relay: bool) -> IceServerSet:
        """Return the STUN servers of the project. With ``relay``, add the
        servers of the TURN client, with new credentials.

        Raises:
            ConnectionError: The TURN client is refused, or cannot reach the
                Cloud Function.
        """
        if not relay:
            return IceServerSet(self._stun_servers, None)
        try:
            turn_server_set = await self._turn_client.fetch_ice_servers()
        except ConnectionUnavailableError as err:
            raise ConnectionError(str(err)) from err
        servers = [*self._stun_servers, *turn_server_set.servers]
        return IceServerSet(servers, turn_server_set.lifetime_seconds)

    def has_relay(self) -> bool:
        return self._turn_client is not None

    async def say_hello(self, email: str, peers: list[str]) -> None:
        """Say hello to each of ``peers``. A failed hello does not stop the
        hellos to the other peers.

        Raises:
            ConnectionError: The database refuses a hello, as it does to a peer
                that did not accept ``email``, or cannot be reached. The error
                names each peer that got no hello.
        """
        hello = {
            TYPE_FIELD: HELLO,
            SESSION_ID_FIELD: self._signaling_session.session_id,
        }
        # peer email -> why its hello failed
        errors_by_peer: dict[str, ConnectionError] = {}
        my_email = self._signaling_session.email
        for peer in peers:
            hello_path = f"{sender_signals_path(peer, my_email)}/{HELLO_SLOT}"
            try:
                await self._call_database(self._database.put, hello_path, hello)
            except ConnectionError as err:
                errors_by_peer[peer] = err
        if errors_by_peer:
            reasons = "; ".join(
                f"{peer}: {err}" for peer, err in errors_by_peer.items()
            )
            raise ConnectionError(f"No hello reached {reasons}")

    async def offer(self, sender: str, receiver: str, sdp: str) -> str:
        """Send the offer, and wait for the reply of ``receiver``.

        Raises:
            ConnectionRefusedError: ``receiver`` refuses the offer.
            ConnectionError: The session ends before the reply comes.
        """
        offer_id = uuid.uuid4().hex
        reply = self._signaling_session.loop.create_future()
        self._pending_replies_by_offer_id[offer_id] = reply
        try:
            offer = {TYPE_FIELD: OFFER, OFFER_ID_FIELD: offer_id, SDP_FIELD: sdp}
            await self._send_signal(receiver, offer)
            return await reply
        finally:
            self._pending_replies_by_offer_id.pop(offer_id, None)

    async def close(self, email: str) -> None:
        self._signaling_session.closing_or_ended = True
        for task in self._tasks:
            task.cancel()
        await asyncio.to_thread(self._signaling_session.stream.close)

    def _on_event(self, event: FirebaseStreamEvent) -> None:
        """Runs on the thread of the stream."""
        self._signaling_session.loop.call_soon_threadsafe(self._handle_event, event)

    def _on_end(self, error: OSError) -> None:
        """Runs on the thread of the stream."""
        self._signaling_session.loop.call_soon_threadsafe(
            self._maybe_end_session, error
        )

    def _handle_event(self, event: FirebaseStreamEvent) -> None:
        # Tasks start in the order of the events.
        self._start_task(self._process_event(event))

    async def _process_event(self, event: FirebaseStreamEvent) -> None:
        signals = signals_in_firebase_event(event)
        if self._signaling_session.started.done():
            await self._handle_signals(signals)
        else:
            self._signaling_session.started.set_result(None)
            await self._maybe_delete_signals(signals)

    async def _handle_signals(self, signals: list[Signal]) -> None:
        # A stream opened again after its ID token expired starts with what is
        # in the inbox, so a signal can come twice. A hello can come again in
        # its slot, and handling it twice does no harm.
        new_signals = [
            s
            for s in signals
            if s.signal_id == HELLO_SLOT
            or s.signal_id not in self._signaling_session.handled_signal_ids
        ]
        self._signaling_session.handled_signal_ids.update(
            s.signal_id for s in new_signals if s.signal_id != HELLO_SLOT
        )
        await self._maybe_delete_signals(new_signals)
        for signal in new_signals:
            self._handlers_by_signal_type[signal.fields[TYPE_FIELD]](signal)

    async def _maybe_delete_signals(self, signals: list[Signal]) -> None:
        if signals:
            my_inbox = inbox_path(self._signaling_session.email)
            deletes = {
                f"{my_inbox}/{s.sender_key}/{s.signal_id}": None for s in signals
            }
            await self._call_database(self._database.update, deletes)

    def _handle_hello(self, signal: Signal) -> None:
        self._signaling_session.handlers.on_hello(
            signal.sender, signal.fields[SESSION_ID_FIELD]
        )

    def _handle_offer(self, signal: Signal) -> None:
        task = self._start_task(self._answer_offer(signal), ends_session=False)
        task.add_done_callback(
            lambda done: self._maybe_report_failed_answer(done, signal.sender)
        )

    async def _answer_offer(self, signal: Signal) -> None:
        reply = {OFFER_ID_FIELD: signal.fields[OFFER_ID_FIELD]}
        try:
            sdp = await self._signaling_session.handlers.on_offer(
                signal.sender, signal.fields[SDP_FIELD]
            )
        except ConnectionRefusedError as err:
            refusal = {**reply, TYPE_FIELD: REFUSE, REASON_FIELD: str(err)}
            await self._send_signal(signal.sender, refusal)
        else:
            answer = {**reply, TYPE_FIELD: ANSWER, SDP_FIELD: sdp}
            await self._send_signal(signal.sender, answer)

    def _maybe_report_failed_answer(
        self, answer_task: asyncio.Task, sender: str
    ) -> None:
        """Give the reason to ``on_answer_failed`` if ``answer_task`` failed."""
        if answer_task.cancelled() or answer_task.exception() is None:
            return
        self._signaling_session.handlers.on_answer_failed(
            ConnectionError(
                f"Could not answer the offer of {sender}: {answer_task.exception()!r}"
            )
        )

    def _handle_answer(self, signal: Signal) -> None:
        # An offer removes its entry when it no longer waits. Then a late reply
        # finds no entry, and the client ignores it.
        offer_id = signal.fields[OFFER_ID_FIELD]
        if offer_id in self._pending_replies_by_offer_id:
            self._pending_replies_by_offer_id.pop(offer_id).set_result(
                signal.fields[SDP_FIELD]
            )

    def _handle_refuse(self, signal: Signal) -> None:
        offer_id = signal.fields[OFFER_ID_FIELD]
        if offer_id in self._pending_replies_by_offer_id:
            refusal = ConnectionRefusedError(signal.fields[REASON_FIELD])
            self._pending_replies_by_offer_id.pop(offer_id).set_exception(refusal)

    def _maybe_end_session(self, error: BaseException) -> None:
        """Fail what waits on the session, stop the stream, and give the reason
        to ``on_closed``, unless the session is closing.

        Before the first event of the stream, only ``listen_in_background``
        raises: no session has started, and the stream thread has ended.
        """
        if self._signaling_session.closing_or_ended:
            return
        self._signaling_session.closing_or_ended = True
        ended = ConnectionError(f"The signaling session ended: {error!r}")
        if not self._signaling_session.started.done():
            self._signaling_session.started.set_exception(ended)
            return
        for reply in self._pending_replies_by_offer_id.values():
            if not reply.done():
                reply.set_exception(ended)
        self._signaling_session.loop.run_in_executor(
            None, self._signaling_session.stream.close
        )
        self._signaling_session.handlers.on_closed(ended)

    def _start_task(
        self, coroutine: Coroutine[Any, Any, None], ends_session: bool = True
    ) -> asyncio.Task:
        """Run ``coroutine`` as a task. If ``ends_session``, its failure ends the
        session."""
        task = asyncio.create_task(coroutine)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        if ends_session:
            task.add_done_callback(self._maybe_end_session_on_failure)
        return task

    def _maybe_end_session_on_failure(self, task: asyncio.Task) -> None:
        if task.cancelled():
            return
        error = task.exception()
        if error is not None:
            self._maybe_end_session(error)

    async def _send_signal(self, receiver: str, fields: dict[str, str]) -> None:
        await self._call_database(
            self._database.post,
            sender_signals_path(receiver, self._signaling_session.email),
            fields,
        )

    async def _call_database(self, call: Callable[..., T], *args: Any) -> T:
        """Run a blocking database call on a worker thread.

        Raises:
            ConnectionError: The database refuses the call, or cannot be
                reached.
        """
        try:
            return await asyncio.to_thread(call, *args)
        except ConnectionUnavailableError as err:
            raise ConnectionError(str(err)) from err

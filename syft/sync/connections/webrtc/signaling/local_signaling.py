"""Signaling between peers in one process."""

import asyncio
import uuid
from dataclasses import dataclass

from syft.sync.connections.webrtc.signaling.signaling import (
    IceServerSet,
    SignalHandlers,
    Signaling,
)


@dataclass(frozen=True)
class SignalingSession:
    handlers: SignalHandlers
    # A new id at each listen_in_background.
    session_id: str
    # The loop that runs the handlers.
    loop: asyncio.AbstractEventLoop


class LocalSignaling(Signaling):
    """Gives each hello and each offer directly to the receiver.

    The callbacks run on the loop of the receiver. A peer is online while it
    listens.
    """

    def __init__(self):
        # email -> its listener
        self._listeners: dict[str, SignalingSession] = {}

    async def listen_in_background(self, email: str, handlers: SignalHandlers) -> None:
        """A session in one process ends only at ``close``, so ``on_closed``
        never runs. A failed answer goes to the offerer as an error, so
        ``on_answer_failed`` never runs."""
        self._listeners[email] = SignalingSession(
            handlers, uuid.uuid4().hex, asyncio.get_running_loop()
        )

    async def fetch_ice_servers(self, email: str, relay: bool) -> IceServerSet:
        # Peers in one process reach each other with no STUN or TURN server.
        return IceServerSet([], None)

    def has_relay(self) -> bool:
        return False

    async def say_hello(self, email: str, peers: list[str]) -> None:
        session_id = self._listeners[email].session_id
        for peer in peers:
            if peer in self._listeners:
                listener = self._listeners[peer]
                listener.loop.call_soon_threadsafe(
                    listener.handlers.on_hello, email, session_id
                )

    async def offer(self, sender: str, receiver: str, sdp: str) -> str:
        if receiver not in self._listeners:
            raise ConnectionError(f"{receiver} is not listening for offers")
        listener = self._listeners[receiver]
        answer = asyncio.run_coroutine_threadsafe(
            listener.handlers.on_offer(sender, sdp), listener.loop
        )
        return await asyncio.wrap_future(answer)

    async def close(self, email: str) -> None:
        del self._listeners[email]

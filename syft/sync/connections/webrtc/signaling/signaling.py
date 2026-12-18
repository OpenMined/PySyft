"""How two WebRTC peers find each other online, and swap session descriptions
before they connect."""

from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

# (sender email, offer sdp) -> answer sdp
OnOffer = Callable[[str, str], Awaitable[str]]
# (sender email, sender session id) for each hello. The session id is new at
# each listen_in_background of the sender.
OnHello = Callable[[str, str], None]
# The signaling calls it with the reason when a session ends before ``close``.
OnClosed = Callable[[ConnectionError], None]
# The signaling calls it with the reason when it fails to answer an offer for a
# reason other than a refusal.
OnAnswerFailed = Callable[[ConnectionError], None]
# Each item is an RTCIceServer as JSON: "urls", and "username" and
# "credential" for a TURN server.
IceServers = list[dict[str, Any]]


@dataclass(frozen=True)
class IceServerSet:
    servers: IceServers
    # How long the TURN credentials work, or None if they do not expire.
    lifetime_seconds: float | None


@dataclass(frozen=True)
class SignalHandlers:
    """What a listening client does with the signals that reach it."""

    # Answers each offer.
    on_offer: OnOffer
    # Gets each hello.
    on_hello: OnHello
    # Gets the reason when the session ends before ``close``.
    on_closed: OnClosed
    # Gets the reason when an answer fails for another reason than a refusal.
    on_answer_failed: OnAnswerFailed


class Signaling(ABC):
    """Tells peers that a client is online, and carries one peer's offer to
    another and the answer back."""

    @abstractmethod
    async def listen_in_background(self, email: str, handlers: SignalHandlers) -> None:
        """Start a session that listens for hellos and offers to ``email``, and
        return when it listens.

        From then on, the signaling gives each signal to ``handlers``, on the
        loop that called this method.
        """

    @abstractmethod
    async def fetch_ice_servers(self, email: str, relay: bool) -> IceServerSet:
        """Return the ICE servers for a new peer connection of ``email``.

        ICE servers help two peers find a path between them. STUN servers find
        the public address of a peer, for a direct path. With ``relay``, the
        set also holds TURN servers with new credentials. They relay the
        traffic when no direct path works.
        """

    @abstractmethod
    def has_relay(self) -> bool:
        """Return whether ``fetch_ice_servers`` can give TURN servers, so that a
        connect can try again through a relay."""

    @abstractmethod
    async def say_hello(self, email: str, peers: list[str]) -> None:
        """Tell each of ``peers`` that ``email`` is online.

        A peer that is offline never gets the hello.
        """

    @abstractmethod
    async def offer(self, sender: str, receiver: str, sdp: str) -> str:
        """Send ``sender``'s offer to ``receiver``; return its answer."""

    @abstractmethod
    async def close(self, email: str) -> None:
        """Close the signaling for ``email``.

        Then ``email`` gets no more hellos and no more offers.
        """

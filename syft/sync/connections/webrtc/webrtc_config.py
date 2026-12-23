"""How a client reaches its peers over WebRTC.

This module imports nothing from the ``webrtc`` extra, so login can use it
without that extra installed.
"""

from typing import ClassVar

from pydantic import ConfigDict, ValidationInfo, field_validator

from syft.sync.connections.base_connection import ConnectionConfig, TransportLogin
from syft.sync.connections.protocols import Transport
from syft.sync.connections.webrtc.firebase.firebase_login import FirebaseLogin
from syft.sync.connections.webrtc.webrtc_transport import WebRTCTransport


class WebRTCConfig(ConnectionConfig):
    """The Firebase project that carries the signaling and the peering of a
    WebRTC client. ``infra/firebase/README.md`` tells how to set one up."""

    model_config = ConfigDict(frozen=True)
    login_class: ClassVar[type[TransportLogin]] = FirebaseLogin
    transport_class: ClassVar[type[Transport]] = WebRTCTransport
    transport_name: ClassVar[str] = "WebRTC"
    # A WebRTC client has no store, and no collections yet.
    persists_owner_state: ClassVar[bool] = False
    carries_collections: ClassVar[bool] = False

    firebase_project_id: str
    # The web API key of the project. It is not a secret.
    firebase_api_key: str
    # The host of the Firebase emulators that replace the project, or None for
    # the real project.
    firebase_emulator_host: str | None = None
    # True lets peers connect through the TURN relay when no direct path
    # works. Off by default, so that no client uses the relay by accident.
    use_turn_relay: bool = False

    @field_validator("firebase_project_id", "firebase_api_key")
    @classmethod
    def _check_not_empty(cls, value: str, info: ValidationInfo) -> str:
        if not value:
            raise ValueError(f"{info.field_name} must not be empty")
        return value

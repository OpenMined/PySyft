from pathlib import Path
from typing import ClassVar

from pydantic import field_validator

from syft.sync.connections.base_connection import ConnectionConfig, TransportLogin
from syft.sync.connections.protocols import Transport
from syft.sync.connections.drive.drive_connections import DriveTransport
from syft.sync.connections.drive.drive_login import DriveLogin
from syft.sync.utils.syftbox_utils import lowercase_email


class GdriveConnectionConfig(ConnectionConfig):
    login_class: ClassVar[type[TransportLogin]] = DriveLogin
    transport_class: ClassVar[type[Transport]] = DriveTransport
    transport_name: ClassVar[str] = "Google Drive"
    stores_owner_state: ClassVar[bool] = True
    carries_collections: ClassVar[bool] = True

    email: str
    token_path: Path | None = None
    # Take the changes feed's bookmark when the client is built. Else the first
    # load_peers takes it, and misses what peers shared before then.
    bookmark_at_build: bool = True

    @field_validator("email")
    @classmethod
    def _lowercase_email(cls, email: str) -> str:
        return lowercase_email(email)

    @classmethod
    def from_token_path(cls, email: str, token_path: Path) -> "GdriveConnectionConfig":
        return cls(email=email, token_path=token_path)

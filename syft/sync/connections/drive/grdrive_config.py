from pathlib import Path

from pydantic import field_validator

from syft.sync.utils.syftbox_utils import lowercase_email
from syft.sync.connections.base_connection import ConnectionConfig


class GdriveConnectionConfig(ConnectionConfig):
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

"""Types shared by the connections of every backend."""

from enum import Enum
from pathlib import Path

from pydantic import BaseModel, ConfigDict, PrivateAttr


class MessageKind(str, Enum):
    """What a message carries. Both kinds can travel between the same two peers."""

    # Data scientist -> data owner: proposed file changes (job submissions).
    PROPOSED_CHANGES = "proposed_changes"
    # Data owner -> data scientist: accepted file change events (results).
    FILE_EVENTS = "file_events"


class SendStatus(str, Enum):
    """What ``P2PConnection.send`` achieved."""

    # Stored where the peer will find it, even while it is offline.
    DELIVERED = "delivered"
    # Not stored yet; confirmed later through ``P2PConnection.delivered()``.
    QUEUED = "queued"


class RawMessage(BaseModel):
    """One received message, as bytes, before decoding or decryption.

    ``sender`` is set by the connection from where the message came from,
    never from its contents. ``handle`` is opaque: only the connection that
    returned the message reads it, to mark it processed.

    The bytes are in memory, or in a file that ``data`` reads only when asked:
    a receiver that downloads many messages to files holds one in memory at a
    time.
    """

    model_config = ConfigDict(frozen=True)

    sender: str
    msg_id: str
    kind: MessageKind
    handle: str | None = None

    # Not fields: ``data`` gives the bytes from one of them.
    _data: bytes | None = PrivateAttr(default=None)
    _data_file: Path | None = PrivateAttr(default=None)

    def __init__(
        self, *, data: bytes | None = None, data_file: Path | None = None, **fields
    ) -> None:
        """Pass the bytes as ``data``, or the file that holds them as
        ``data_file``.

        Raises:
            ValueError: if both or neither are given.
        """
        if (data is None) == (data_file is None):
            raise ValueError("A message has either data or a data_file.")
        super().__init__(**fields)
        self._data = data
        self._data_file = data_file

    @property
    def data(self) -> bytes:
        """The bytes of the message, read from its file if it has one."""
        if self._data_file is not None:
            return self._data_file.read_bytes()
        return self._data

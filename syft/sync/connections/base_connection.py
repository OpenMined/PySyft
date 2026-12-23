from abc import ABC, abstractmethod
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar, Self

from pydantic import BaseModel

if TYPE_CHECKING:
    from syft.sync.connections.protocols import Transport


class FileCollection(BaseModel):
    """A collection of files that can be shared and synced."""

    folder_id: str
    tag: str
    content_hash: str
    has_any_permission: bool = False
    # The layout this collection holds, as written into the folder name. An owner
    # publishes one collection per layout its audience reads; "" is the original
    # layout. See CollectionSyncSpec.
    variant: str = ""


class TransportLogin(ABC):
    """The login of a client to one transport, such as Google Drive or
    Firebase. Each ``ConnectionConfig`` names its login class, so the login
    steps of every transport are the same."""

    @classmethod
    @abstractmethod
    def from_config(
        cls, config: "ConnectionConfig", email: str, syftbox_folder: Path
    ) -> Self:
        """Return the login of the client of ``email`` to the transport of
        ``config``."""

    @abstractmethod
    def sign_in(self) -> None:
        """Sign in to the transport, and check that the login is the account
        of the client."""

    @abstractmethod
    def handle_version_mismatches(self) -> bool:
        """Check the version files of the client on the transport.

        Returns:
            Whether a version mismatch kept the data, so the state needs a
            repair.
        """


class ConnectionConfig(BaseModel):
    """How to log in to one platform. Each platform has its own subclass, such
    as ``GdriveConnectionConfig``."""

    login_class: ClassVar[type[TransportLogin]]
    transport_class: ClassVar[type["Transport"]]
    # The name of the transport in messages, such as "Google Drive".
    transport_name: ClassVar[str]
    # Whether an owner store over this transport keeps the owner state: the
    # event log, the rolling state and the checkpoints.
    persists_owner_state: ClassVar[bool]
    # Whether collections, such as datasets, go over this transport.
    carries_collections: ClassVar[bool]

"""The router's connections on Google Drive.

Each connection has its own module: ``drive_p2p``, ``drive_owner_store``,
``drive_watcher_store``, ``drive_collections`` and ``drive_peering``. They share one ``DriveCachedClient``,
which holds the Drive client. ``DriveTransport`` builds them.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from syft.sync.connections.drive.drive_cached_client import DriveCachedClient
from syft.sync.connections.drive.drive_collections import DriveCollectionsConnection
from syft.sync.connections.drive.drive_owner_store import DriveOwnerStoreConnection
from syft.sync.connections.drive.drive_p2p import DriveP2PConnection
from syft.sync.connections.drive.drive_peering import DrivePeeringConnection
from syft.sync.connections.drive.drive_watcher_store import (
    DriveWatcherStoreConnection,
)
from syft.sync.connections.protocols import Connections, Transport
from syft.sync.platforms.gdrive_files_platform import GdriveFilesPlatform

if TYPE_CHECKING:
    from syft.sync.connections.drive.grdrive_config import GdriveConnectionConfig


@dataclass(frozen=True)
class DriveTransport(Transport):
    """The connections of a client over one Google Drive account."""

    cached_client: DriveCachedClient

    @classmethod
    def from_config(
        cls, config: "GdriveConnectionConfig", email: str, syftbox_folder: Path
    ) -> "DriveTransport":
        return cls(DriveCachedClient.from_config(config))

    def build_connections(self) -> Connections:
        return Connections(
            p2p_con=DriveP2PConnection(self.cached_client),
            owner_store_con=DriveOwnerStoreConnection(self.cached_client),
            watcher_store_con=DriveWatcherStoreConnection(self.cached_client),
            collections_con=DriveCollectionsConnection(self.cached_client),
            peering_con=DrivePeeringConnection(self.cached_client),
            platform=GdriveFilesPlatform(),
        )


def drive_cached_client_of(connections: Connections) -> DriveCachedClient:
    """The ``DriveCachedClient`` under ``connections``, for tests and tools that
    need Drive itself. The sync code reaches Drive only through the components.
    Raises if the connections are not built on Drive."""
    store = connections.owner_store_con
    if not isinstance(store, DriveOwnerStoreConnection):
        raise TypeError("These connections are not built on Google Drive")
    return store._cached_client

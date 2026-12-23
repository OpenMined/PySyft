"""The login each connection of the router uses, as plain config."""

from typing import Self

from pydantic import BaseModel

from syft.sync.connections.base_connection import ConnectionConfig
from syft.sync.connections.protocols import CONNECTION_FIELDS


class ConnectionRouterConfig(BaseModel):
    """The login each connection of the router uses.
    ``SyftboxManager.from_config`` builds the ``Connections`` from it: every
    connection over one Google Drive login or one WebRTC config, or the mix
    of ``webrtc_with_drive``."""

    p2p_con: ConnectionConfig
    owner_store_con: ConnectionConfig
    watcher_store_con: ConnectionConfig
    collections_con: ConnectionConfig
    peering_con: ConnectionConfig

    @classmethod
    def one_connection(cls, connection_config: ConnectionConfig) -> Self:
        """Every component over the same connection."""
        return cls(**{name: connection_config for name in CONNECTION_FIELDS})

    @classmethod
    def webrtc_with_drive(
        cls, webrtc_config: ConnectionConfig, drive_config: ConnectionConfig
    ) -> Self:
        """Messages over WebRTC and peering through Firebase, with
        ``webrtc_config``. The stores and the collections over Google Drive,
        with ``drive_config``."""
        return cls(
            p2p_con=webrtc_config,
            peering_con=webrtc_config,
            owner_store_con=drive_config,
            watcher_store_con=drive_config,
            collections_con=drive_config,
        )

    def connection_configs(self) -> list[ConnectionConfig]:
        return [getattr(self, name) for name in CONNECTION_FIELDS]

    def transport_configs(self) -> list[ConnectionConfig]:
        """Return the config of each transport of the router, once each, the
        peering one first."""
        transport_configs = [self.peering_con]
        for connection_config in self.connection_configs():
            if connection_config not in transport_configs:
                transport_configs.append(connection_config)
        return transport_configs

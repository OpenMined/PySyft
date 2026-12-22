"""The router's connections over WebRTC, with signaling and peering through a
Firebase project."""

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from syft.sync.connections.noop_owner_store import NoopOwnerStoreConnection
from syft.sync.connections.noop_watcher_store import NoopWatcherStoreConnection
from syft.sync.connections.protocols import Connections, Transport
from syft.sync.connections.webrtc.firebase.auth import FirebaseSession
from syft.sync.connections.webrtc.firebase.database import FirebaseDatabaseClient
from syft.sync.connections.webrtc.firebase.database_peering import (
    FirebaseDatabasePeeringConfig,
    FirebaseDatabasePeeringConnection,
)
from syft.sync.connections.webrtc.firebase.database_signaling import (
    FirebaseSignaling,
)
from syft.sync.connections.webrtc.firebase.project import FirebaseProject
from syft.sync.connections.webrtc.webrtc_collections import WebRTCCollectionsConnection
from syft.sync.connections.webrtc.webrtc_p2p import WebRTCP2PConnection
from syft.sync.platforms.webrtc_platform import WebRTCPlatform

if TYPE_CHECKING:
    from syft.sync.connections.webrtc.webrtc_config import WebRTCConfig


@dataclass(frozen=True)
class WebRTCTransport(Transport):
    """The connections of a client through one Firebase project, over the
    session that the login saved. A WebRTC client has no store, and no
    collections yet."""

    email: str
    syftbox_folder: Path
    database: FirebaseDatabaseClient
    signaling: FirebaseSignaling

    @classmethod
    def from_config(
        cls, config: "WebRTCConfig", email: str, syftbox_folder: Path
    ) -> "WebRTCTransport":
        project = FirebaseProject.from_config(config)
        session = FirebaseSession.from_saved(project, syftbox_folder)
        database = FirebaseDatabaseClient(project, session)
        signaling = FirebaseSignaling.from_project(
            project, session, database, config.use_turn_relay
        )
        return cls(email, syftbox_folder, database, signaling)

    def connections(self) -> Connections:
        p2p_con = WebRTCP2PConnection.open_over_aiortc(
            self.email, self.syftbox_folder, self.signaling
        )
        peering_config = FirebaseDatabasePeeringConfig(self.email)
        return Connections(
            p2p_con=p2p_con,
            owner_store_con=NoopOwnerStoreConnection(),
            watcher_store_con=NoopWatcherStoreConnection(),
            collections_con=WebRTCCollectionsConnection(),
            peering_con=FirebaseDatabasePeeringConnection(
                peering_config, self.database
            ),
            platform=WebRTCPlatform(),
        )

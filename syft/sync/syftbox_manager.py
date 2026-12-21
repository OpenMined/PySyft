import fcntl
import logging
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, List, Optional, cast

from pydantic import BaseModel, ConfigDict, PrivateAttr, field_validator

from syft.sync.callback_mixin import BaseModelCallbackMixin
from syft.sync.checkpoints.checkpoint import DEFAULT_CHECKPOINT_EVENT_THRESHOLD
from syft.sync.connections.config import ConnectionRouterConfig
from syft.sync.connections.connection_router import ConnectionRouter
from syft.sync.connections.drive import mock_drive_service
from syft.sync.connections.drive.drive_cached_client import DriveCachedClient
from syft.sync.connections.drive.drive_collections import DriveCollectionsConnection
from syft.sync.connections.drive.drive_connections import drive_cached_client_of
from syft.sync.connections.drive.drive_owner_store import DriveOwnerStoreConnection
from syft.sync.connections.drive.drive_p2p import DriveP2PConnection
from syft.sync.connections.drive.drive_peering import DrivePeeringConnection
from syft.sync.connections.drive.drive_watcher_store import (
    DriveWatcherStoreConnection,
)
from syft.sync.connections.drive.grdrive_config import GdriveConnectionConfig
from syft.sync.connections.noop_owner_store import NoopOwnerStoreConnection
from syft.sync.connections.noop_watcher_store import NoopWatcherStoreConnection
from syft.sync.connections.protocols import Connections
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
from syft.sync.connections.webrtc.mock.fake_peer_connections import (
    FakeNetwork,
    FakePeerConnections,
)
from syft.sync.connections.webrtc.peer_connections import PeerConnections
from syft.sync.connections.webrtc.signaling.local_signaling import LocalSignaling
from syft.sync.connections.webrtc.webrtc_collections import WebRTCCollectionsConnection
from syft.sync.connections.webrtc.webrtc_config import WebRTCConfig
from syft.sync.connections.webrtc.webrtc_p2p import (
    DELIVERY_TIMEOUT_SECONDS,
    WebRTCP2PConnection,
)
from syft.sync.encryption_policy import EncryptionPolicy
from syft.sync.events.file_change_event import (
    FileChangeEvent,
    FileChangeEventsMessage,
)
from syft.sync.file_writer import FileWriter
from syft.sync.job_file_change_handler import JobFileChangeHandler
from syft.sync.peers.peer import Peer, PeerNotReadyError
from syft.sync.peers.peer_list import PeerList
from syft.sync.peers.peer_store import PeerStore
from syft.sync.platforms.base_platform import BasePlatform
from syft.sync.platforms.gdrive_files_platform import GdriveFilesPlatform
from syft.sync.platforms.webrtc_platform import WebRTCPlatform
from syft.sync.sync.caches.datasite_owner_cache import (
    DataSiteOwnerEventCacheConfig,
)
from syft.sync.sync.caches.datasite_watcher_cache import (
    DataSiteWatcherCacheConfig,
)
from syft.sync.sync.collection_spec import CollectionSyncSpec
from syft.sync.sync.datasite_owner_syncer import (
    MIN_MESSAGES_COMPACT,
    DatasiteOwnerSyncer,
    DatasiteOwnerSyncerConfig,
)
from syft.sync.sync.datasite_watcher_syncer import (
    DatasiteWatcherSyncer,
    DatasiteWatcherSyncerConfig,
)
from syft.sync.utils.path_filters import is_normal_syncable_path
from syft.sync.utils.syftbox_utils import (
    lowercase_email,
    random_email,
    random_syftbox_folder_for_testing,
)
from syft.sync.utils.waiting import (
    DEFAULT_POLL_INTERVAL,
    DEFAULT_WAIT_TIMEOUT,
)
from syft.sync.version.peer_manager import (
    PeerManager,
    PeerManagerConfig,
)
from syft.utils import resolve_path

logger = logging.getLogger(__name__)

COLAB_DEFAULT_SYFTBOX_FOLDER = Path("/")
JUPYTER_DEFAULT_SYFTBOX_FOLDER = Path.home() / "SyftBox"
# Seconds between polls while a Drive test pair waits for the peering.
TEST_PAIR_POLL_INTERVAL = 1

# ANSI codes for highlighting important warnings in terminals / notebooks.
_ANSI_RED = "\033[1;91m"
_ANSI_RESET = "\033[0m"


def get_jupyter_default_syftbox_folder(email: str):
    return Path.home() / f"SyftBox_{email}"


def get_colab_default_syftbox_folder(email: str):
    return Path("/content") / f"SyftBox_{email}"


def default_collections_folder(
    syftbox_folder: Path | str,
    email: str,
    collection_specs: list["CollectionSyncSpec"],
) -> Path | None:
    """Local folder holding a datasite's collections.

    Derived from the first (public) collection spec by convention; returns
    ``None`` when no specs are configured (the generic engine has no
    collections of its own).
    """

    # get the first shareable spec
    spec = next((s for s in collection_specs if not s.owner_only), None)
    if spec is None:
        return None
    return Path(syftbox_folder) / email / spec.local_subpath


def default_collection_variants(
    collection_specs: list["CollectionSyncSpec"],
) -> list[str]:
    """Layout variants published under ``default_collections_folder``.

    Same convention as that function: the first shareable spec owns the folder,
    so its layouts name the subdirectories inside it.
    """
    spec = next((s for s in collection_specs if not s.owner_only), None)
    if spec is None:
        return []
    return [layout.variant for layout in spec.layouts]


def resolve_persist_owner_state(
    connection_router_config: ConnectionRouterConfig, persist_owner_state: bool | None
) -> bool:
    """Return whether the DO keeps its owner state. With None, it does when
    its owner store keeps the owner state. A webrtc_only DO has no such store,
    and restarts from its local caches.

    Raises:
        ValueError: ``persist_owner_state`` is True, and the owner store keeps
            no owner state.
    """
    owner_store_config = connection_router_config.owner_store_con
    if persist_owner_state is None:
        return owner_store_config.stores_owner_state
    if persist_owner_state and not owner_store_config.stores_owner_state:
        raise ValueError(
            f"A client whose owner store goes over {owner_store_config.transport_name} "
            "keeps no owner state: pass no persist_owner_state, or False, got True"
        )
    return persist_owner_state


def check_collection_specs_have_transport(
    connection_router_config: ConnectionRouterConfig,
    collection_specs: list["CollectionSyncSpec"],
) -> None:
    """Check that the collections of ``collection_specs`` have a transport.

    Raises:
        ValueError: The collections go over a transport that carries no
            collections, such as WebRTC, and collection specs come with them.
    """
    collections_config = connection_router_config.collections_con
    if collection_specs and not collections_config.carries_collections:
        raise ValueError(
            f"Datasets do not go over {collections_config.transport_name} yet: "
            f"pass no collection_specs, got {collection_specs}"
        )


def _peer_email_of(email_or_peer: str | Peer) -> str:
    """The email of ``email_or_peer``, in lowercase as a typed email may not be."""
    if isinstance(email_or_peer, Peer):
        return email_or_peer.email
    return lowercase_email(email_or_peer)


class SyftboxManagerConfig(BaseModel):
    email: str
    syftbox_folder: Path
    has_ds_role: bool = False
    has_do_role: bool = False
    use_in_memory_cache: bool = True
    # Keep the owner-only state used to restore this datasite later: event
    # log, rolling state, checkpoints. Off for datasites that can never
    # restore (see syft-enclave's EnclaveSettings).
    persist_owner_state: bool = True
    # The login each connection of the router uses. Only the manager reads
    # it: it builds the connections from it and shares them with every part.
    # None when the caller passes connections to SyftboxManager.from_config
    # instead, as tests do with a mock Drive.
    connection_router_config: ConnectionRouterConfig | None = None

    datasite_owner_syncer_config: DatasiteOwnerSyncerConfig
    peer_manager_config: PeerManagerConfig

    datasite_watcher_syncer_config: DatasiteWatcherSyncerConfig

    @field_validator("email")
    @classmethod
    def _lowercase_email(cls, email: str) -> str:
        return lowercase_email(email)

    @classmethod
    def for_colab(
        cls,
        email: str,
        # The login of each connection.
        connection_router_config: ConnectionRouterConfig,
        has_ds_role: bool = False,
        has_do_role: bool = False,
        encryption: bool | None = None,
        # None: by the mode. A webrtc_only client keeps no owner state.
        persist_owner_state: bool | None = None,
        persist_watcher_state: bool = True,
        freeze_private_datasets: bool = True,
        skip_peer_on_patch_version_diff: Optional[
            bool
        ] = None,  # None: value is determined by the role
        force_ignore_peer_version: bool = False,
        collection_specs: list["CollectionSyncSpec"] | None = None,
    ):
        if not has_ds_role and not has_do_role:
            raise ValueError("At least one of has_ds_role or has_do_role must be True")

        # No collection specs by default: the generic sync engine knows nothing
        # about custom collections (eg: datasets or jobs).
        if collection_specs is None:
            collection_specs = []

        email = lowercase_email(email)
        syftbox_folder = get_colab_default_syftbox_folder(email)
        use_in_memory_cache = False
        collections_folder = default_collections_folder(
            syftbox_folder, email, collection_specs
        )
        collection_variants = default_collection_variants(collection_specs)
        check_collection_specs_have_transport(
            connection_router_config, collection_specs
        )
        persist_owner_state = resolve_persist_owner_state(
            connection_router_config, persist_owner_state
        )
        datasite_owner_syncer_config = DatasiteOwnerSyncerConfig(
            email=email,
            persist_owner_state=persist_owner_state,
            syftbox_folder=syftbox_folder,
            collections_folder=collections_folder,
            collection_specs=collection_specs,
            cache_config=DataSiteOwnerEventCacheConfig(
                email=email,
                use_in_memory_cache=use_in_memory_cache,
                syftbox_folder=syftbox_folder,
                collections_folder=collections_folder,
                collection_variants=collection_variants,
            ),
        )
        datasite_watcher_syncer_config = DatasiteWatcherSyncerConfig(
            syftbox_folder=syftbox_folder,
            email=email,
            datasite_watcher_cache_config=DataSiteWatcherCacheConfig(
                email=email,
                persist_watcher_state=persist_watcher_state,
                freeze_private_datasets=freeze_private_datasets,
                use_in_memory_cache=use_in_memory_cache,
                syftbox_folder=syftbox_folder,
                collection_specs=collection_specs,
            ),
        )
        peer_manager_config = PeerManagerConfig(
            syftbox_folder=syftbox_folder,
            email=email,
            has_do_role=has_do_role,
            has_ds_role=has_ds_role,
            encryption_policy=EncryptionPolicy.from_bool(encryption),
            skip_peer_on_patch_version_diff=skip_peer_on_patch_version_diff,
            force_ignore_peer_version=force_ignore_peer_version,
        )
        return cls(
            email=email,
            syftbox_folder=syftbox_folder,
            connection_router_config=connection_router_config,
            has_ds_role=has_ds_role,
            has_do_role=has_do_role,
            use_in_memory_cache=False,
            persist_owner_state=persist_owner_state,
            datasite_owner_syncer_config=datasite_owner_syncer_config,
            datasite_watcher_syncer_config=datasite_watcher_syncer_config,
            peer_manager_config=peer_manager_config,
        )

    @classmethod
    def for_jupyter(
        cls,
        email: str,
        # The login of each connection.
        connection_router_config: ConnectionRouterConfig,
        has_ds_role: bool = False,
        has_do_role: bool = False,
        encryption: bool | None = None,
        # None: by the mode. A webrtc_only client keeps no owner state.
        persist_owner_state: bool | None = None,
        persist_watcher_state: bool = True,
        freeze_private_datasets: bool = True,
        skip_peer_on_patch_version_diff: Optional[
            bool
        ] = None,  # None: value is determined by the role
        force_ignore_peer_version: bool = False,
        collection_specs: list["CollectionSyncSpec"] | None = None,
    ):
        if not has_ds_role and not has_do_role:
            raise ValueError("At least one of has_ds_role or has_do_role must be True")

        # No collection specs by default: the generic sync engine knows nothing
        # about datasets. syft-rds registers its dataset spec at initialization
        # (see syft_rds.config.DATASET_COLLECTION_SPECS).
        if collection_specs is None:
            collection_specs = []

        email = lowercase_email(email)
        syftbox_folder = get_jupyter_default_syftbox_folder(email)
        collections_folder = default_collections_folder(
            syftbox_folder, email, collection_specs
        )
        collection_variants = default_collection_variants(collection_specs)

        check_collection_specs_have_transport(
            connection_router_config, collection_specs
        )
        persist_owner_state = resolve_persist_owner_state(
            connection_router_config, persist_owner_state
        )
        datasite_owner_syncer_config = DatasiteOwnerSyncerConfig(
            email=email,
            persist_owner_state=persist_owner_state,
            syftbox_folder=syftbox_folder,
            collections_folder=collections_folder,
            collection_specs=collection_specs,
            cache_config=DataSiteOwnerEventCacheConfig(
                email=email,
                use_in_memory_cache=False,
                syftbox_folder=syftbox_folder,
                collections_folder=collections_folder,
                collection_variants=collection_variants,
            ),
        )
        datasite_watcher_syncer_config = DatasiteWatcherSyncerConfig(
            syftbox_folder=syftbox_folder,
            email=email,
            datasite_watcher_cache_config=DataSiteWatcherCacheConfig(
                email=email,
                persist_watcher_state=persist_watcher_state,
                freeze_private_datasets=freeze_private_datasets,
                use_in_memory_cache=False,
                syftbox_folder=syftbox_folder,
                collection_specs=collection_specs,
            ),
        )
        peer_manager_config = PeerManagerConfig(
            syftbox_folder=syftbox_folder,
            email=email,
            has_do_role=has_do_role,
            has_ds_role=has_ds_role,
            encryption_policy=EncryptionPolicy.from_bool(encryption),
            skip_peer_on_patch_version_diff=skip_peer_on_patch_version_diff,
            force_ignore_peer_version=force_ignore_peer_version,
        )
        return cls(
            email=email,
            syftbox_folder=syftbox_folder,
            connection_router_config=connection_router_config,
            has_ds_role=has_ds_role,
            has_do_role=has_do_role,
            use_in_memory_cache=False,
            persist_owner_state=persist_owner_state,
            datasite_owner_syncer_config=datasite_owner_syncer_config,
            datasite_watcher_syncer_config=datasite_watcher_syncer_config,
            peer_manager_config=peer_manager_config,
        )

    @classmethod
    def _base_config_for_testing(
        cls,
        email: str | None = None,
        syftbox_folder: Path | None = None,
        has_ds_role: bool = False,
        has_do_role: bool = False,
        use_in_memory_cache: bool = True,
        persist_owner_state: bool = True,
        persist_watcher_state: bool = True,
        freeze_private_datasets: bool = True,
        check_versions: bool = False,
        collection_specs: list["CollectionSyncSpec"] | None = None,
        encryption_policy: EncryptionPolicy = EncryptionPolicy.OPTIONAL,
    ):
        # No collection specs by default: the generic sync engine knows nothing
        # about datasets. syft-rds registers its dataset spec at initialization
        # (see syft_rds.config.DATASET_COLLECTION_SPECS).
        if collection_specs is None:
            collection_specs = []

        syftbox_folder = syftbox_folder or random_syftbox_folder_for_testing()
        email = lowercase_email(email or random_email())
        collections_folder = default_collections_folder(
            syftbox_folder, email, collection_specs
        )
        collection_variants = default_collection_variants(collection_specs)

        datasite_owner_syncer_config = DatasiteOwnerSyncerConfig(
            email=email,
            persist_owner_state=persist_owner_state,
            syftbox_folder=syftbox_folder,
            collections_folder=collections_folder,
            collection_specs=collection_specs,
            cache_config=DataSiteOwnerEventCacheConfig(
                email=email,
                use_in_memory_cache=use_in_memory_cache,
                syftbox_folder=syftbox_folder,
                collections_folder=collections_folder,
                collection_variants=collection_variants,
            ),
        )
        datasite_watcher_syncer_config = DatasiteWatcherSyncerConfig(
            email=email,
            syftbox_folder=syftbox_folder,
            datasite_watcher_cache_config=DataSiteWatcherCacheConfig(
                email=email,
                persist_watcher_state=persist_watcher_state,
                freeze_private_datasets=freeze_private_datasets,
                use_in_memory_cache=use_in_memory_cache,
                syftbox_folder=syftbox_folder,
                collection_specs=collection_specs,
            ),
        )

        peer_manager_config = PeerManagerConfig(
            syftbox_folder=syftbox_folder,
            email=email,
            n_threads=2,  # Use fewer threads for testing
            force_ignore_peer_version=not check_versions,
            has_do_role=has_do_role,
            has_ds_role=has_ds_role,
            encryption_policy=encryption_policy,
        )

        return cls(
            email=email,
            syftbox_folder=syftbox_folder,
            has_ds_role=has_ds_role,
            has_do_role=has_do_role,
            use_in_memory_cache=use_in_memory_cache,
            persist_owner_state=persist_owner_state,
            datasite_owner_syncer_config=datasite_owner_syncer_config,
            datasite_watcher_syncer_config=datasite_watcher_syncer_config,
            peer_manager_config=peer_manager_config,
        )

    @classmethod
    def for_google_drive_testing_connection(
        cls,
        email: str,
        token_path: Path,
        syftbox_folder: str | None = None,
        has_ds_role: bool = False,
        has_do_role: bool = False,
        use_in_memory_cache: bool = True,
        persist_owner_state: bool = True,
        check_versions: bool = False,
        collection_specs: list["CollectionSyncSpec"] | None = None,
    ):
        # No collection specs by default: the generic sync engine knows nothing
        # about datasets. syft-rds registers its dataset spec at initialization
        # (see syft_rds.config.DATASET_COLLECTION_SPECS).
        if collection_specs is None:
            collection_specs = []

        syftbox_folder = syftbox_folder or random_syftbox_folder_for_testing()
        email = lowercase_email(email or random_email())
        collections_folder = default_collections_folder(
            syftbox_folder, email, collection_specs
        )
        collection_variants = default_collection_variants(collection_specs)
        connection_router_config = ConnectionRouterConfig.one_connection(
            GdriveConnectionConfig(email=email, token_path=token_path)
        )
        datasite_owner_syncer_config = DatasiteOwnerSyncerConfig(
            email=email,
            persist_owner_state=persist_owner_state,
            syftbox_folder=syftbox_folder,
            collections_folder=collections_folder,
            collection_specs=collection_specs,
            cache_config=DataSiteOwnerEventCacheConfig(
                email=email,
                use_in_memory_cache=use_in_memory_cache,
                syftbox_folder=syftbox_folder,
                collections_folder=collections_folder,
                collection_variants=collection_variants,
            ),
        )
        datasite_watcher_syncer_config = DatasiteWatcherSyncerConfig(
            syftbox_folder=syftbox_folder,
            email=email,
            datasite_watcher_cache_config=DataSiteWatcherCacheConfig(
                email=email,
                use_in_memory_cache=use_in_memory_cache,
                syftbox_folder=syftbox_folder,
                collection_specs=collection_specs,
            ),
        )

        peer_manager_config = PeerManagerConfig(
            syftbox_folder=syftbox_folder,
            email=email,
            force_ignore_peer_version=not check_versions,
            has_do_role=has_do_role,
            has_ds_role=has_ds_role,
        )
        return cls(
            email=email,
            syftbox_folder=syftbox_folder,
            connection_router_config=connection_router_config,
            persist_owner_state=persist_owner_state,
            datasite_owner_syncer_config=datasite_owner_syncer_config,
            datasite_watcher_syncer_config=datasite_watcher_syncer_config,
            has_ds_role=has_ds_role,
            has_do_role=has_do_role,
            use_in_memory_cache=False,
            peer_manager_config=peer_manager_config,
        )


class SyftboxManager(BaseModelCallbackMixin):
    # needed for peers
    model_config = ConfigDict(arbitrary_types_allowed=True)

    file_writer: FileWriter
    syftbox_folder: Path
    email: str
    dev_mode: bool = False
    datasite_watcher_syncer: DatasiteWatcherSyncer | None = None

    datasite_owner_syncer: DatasiteOwnerSyncer | None = None
    job_file_change_handler: JobFileChangeHandler | None = None
    peer_manager: PeerManager | None = None
    has_do_role: bool = False
    has_ds_role: bool = False
    config: SyftboxManagerConfig | None = None

    _executor: ThreadPoolExecutor = PrivateAttr(
        default_factory=lambda: ThreadPoolExecutor(max_workers=10)
    )

    _PUBLIC_API = (
        "email",
        "syftbox_folder",
        "dev_mode",
        "config",
        "has_do_role",
        "has_ds_role",
        "peer_manager",
        "peers",
        "add_peer",
        "load_peers",
        "approve_peer_request",
        "reject_peer_request",
        "validate_peer_ready",
        "wait_until_peered",
        "sync",
        "create_checkpoint",
        "should_create_checkpoint",
        "try_create_checkpoint",
        "delete_syftbox",
        "write_own_peer_info",
    )

    def __dir__(self):
        return list(self._PUBLIC_API)

    # Version file IO lives in syft.sync.version.local_version, and
    # `write_own_peer_info` writes both the local and the remote file. A
    # local-only writer on the manager leaves the remote file stale, which is
    # the bug that made the login mismatch prompt repeat at every login.

    @property
    def peers(self) -> PeerList:
        """
        Get the combined list of peers (approved + requests).
        Automatically calls sync() before returning peers
        if PRE_SYNC environment variable is set to "true" (case-insensitive).

        PRE_SYNC defaults to "true", so auto-sync is enabled by default.
        To disable auto-sync, set: PRE_SYNC=false

        Returns PeerList with approved peers first, then requests.
        """
        if os.environ.get("PRE_SYNC", "true").lower() == "true":
            self.sync()

        vm = self.peer_manager
        combined = PeerList(
            vm.approved_peers + vm.requested_by_me_peers + vm.requested_by_peer_peers
        )
        for peer in combined:
            peer._manager = self
        return combined

    @classmethod
    def from_config(
        cls,
        config: SyftboxManagerConfig,
        connections: Connections | None = None,
    ):
        """Build a manager and its parts from ``config``.

        Configs hold plain values only (strings, paths, flags), never live
        objects or state. A live object that several parts share is built here,
        once, and passed to each part's ``from_config`` next to its config:
        the peer store and the connection router that holds it, and through
        the router one set of connections for the whole manager.

        ``connections`` replace the ones ``config`` describes.
        Tests pass one over a mock Drive, some with a fake p2p.

        Login (``syft.sync.client_setup.start_client``) gets the credentials
        of the connections, and may prompt for them. This method only loads
        saved credentials. One exception: on Colab, the Google Drive service
        gets its credentials from Colab's own login.
        """
        peer_store = PeerManager.peer_store_from_config(
            config.peer_manager_config, email=config.email
        )
        if connections is None:
            connections = cls._connections_from_config(config)
        connection_router = ConnectionRouter(
            connections=connections, peer_store=peer_store
        )
        file_writer = FileWriter(base_path=config.syftbox_folder)

        datasite_owner_syncer = None
        job_file_change_handler = None
        datasite_watcher_syncer = None

        if config.has_do_role:
            datasite_owner_syncer = DatasiteOwnerSyncer.from_config(
                config.datasite_owner_syncer_config, connection_router
            )

            job_file_change_handler = JobFileChangeHandler()

        if config.has_ds_role:
            datasite_watcher_syncer = DatasiteWatcherSyncer.from_config(
                config.datasite_watcher_syncer_config, connection_router
            )

        peer_manager = PeerManager.from_config(
            config.peer_manager_config, connection_router
        )

        manager_res = cls(
            syftbox_folder=config.syftbox_folder,
            email=config.email,
            file_writer=file_writer,
            datasite_owner_syncer=datasite_owner_syncer,
            job_file_change_handler=job_file_change_handler,
            datasite_watcher_syncer=datasite_watcher_syncer,
            peer_manager=peer_manager,
            has_do_role=config.has_do_role,
            has_ds_role=config.has_ds_role,
            config=config,
        )
        return manager_res

    @staticmethod
    def _connections_from_config(config: SyftboxManagerConfig) -> Connections:
        connection_router_config = config.connection_router_config
        if connection_router_config is None:
            raise ValueError(
                "The config names no connections: set connection_router_config, "
                "or pass connections to SyftboxManager.from_config"
            )
        p2p_config = connection_router_config.p2p_con
        store_config = connection_router_config.owner_store_con
        uses_one_connection = connection_router_config.uses_one_connection()
        if uses_one_connection and isinstance(p2p_config, GdriveConnectionConfig):
            cached_client = DriveCachedClient.from_config(p2p_config)
            return SyftboxManager._drive_connections(cached_client)
        if uses_one_connection and isinstance(p2p_config, WebRTCConfig):
            return SyftboxManager._webrtc_only_connections(config, p2p_config)
        if SyftboxManager._is_webrtc_with_drive(connection_router_config):
            cached_client = DriveCachedClient.from_config(store_config)
            return SyftboxManager._webrtc_with_drive_connections(
                config, p2p_config, cached_client
            )
        raise NotImplementedError(
            f"No connections are built for {connection_router_config!r}"
        )

    @staticmethod
    def _is_webrtc_with_drive(
        connection_router_config: ConnectionRouterConfig,
    ) -> bool:
        """Return whether ``connection_router_config`` is the
        ``webrtc_with_drive`` mode: WebRTC and Firebase for p2p and peering,
        Google Drive for the rest."""
        p2p_config = connection_router_config.p2p_con
        store_config = connection_router_config.owner_store_con
        mode_config = ConnectionRouterConfig.webrtc_with_drive(p2p_config, store_config)
        has_mode_shape = connection_router_config == mode_config
        return (
            has_mode_shape
            and isinstance(p2p_config, WebRTCConfig)
            and isinstance(store_config, GdriveConnectionConfig)
        )

    @staticmethod
    def _drive_connections(cached_client: DriveCachedClient) -> Connections:
        """Every connection of the router over one Google Drive account."""
        return Connections(
            p2p_con=DriveP2PConnection(cached_client),
            owner_store_con=DriveOwnerStoreConnection(cached_client),
            watcher_store_con=DriveWatcherStoreConnection(cached_client),
            collections_con=DriveCollectionsConnection(cached_client),
            peering_con=DrivePeeringConnection(cached_client),
            platform=GdriveFilesPlatform(),
        )

    @staticmethod
    def _webrtc_only_connections(
        config: SyftboxManagerConfig, webrtc_config: WebRTCConfig
    ) -> Connections:
        """The connections of the ``webrtc_only`` mode: WebRTC and Firebase
        for p2p and peering, and no Google Drive."""
        p2p_con, peering_con = (
            SyftboxManager._webrtc_p2p_and_firebase_peering_connections(
                config, webrtc_config
            )
        )
        return Connections(
            p2p_con=p2p_con,
            owner_store_con=NoopOwnerStoreConnection(),
            watcher_store_con=NoopWatcherStoreConnection(),
            collections_con=WebRTCCollectionsConnection(),
            peering_con=peering_con,
            platform=WebRTCPlatform(),
        )

    @staticmethod
    def _webrtc_with_drive_connections(
        config: SyftboxManagerConfig,
        webrtc_config: WebRTCConfig,
        cached_client: DriveCachedClient,
    ) -> Connections:
        """The connections of the ``webrtc_with_drive`` mode: WebRTC and
        Firebase for p2p and peering, and the Google Drive of ``cached_client``
        for the stores and the collections."""
        p2p_con, peering_con = (
            SyftboxManager._webrtc_p2p_and_firebase_peering_connections(
                config, webrtc_config
            )
        )
        return Connections(
            p2p_con=p2p_con,
            owner_store_con=DriveOwnerStoreConnection(cached_client),
            watcher_store_con=DriveWatcherStoreConnection(cached_client),
            collections_con=DriveCollectionsConnection(cached_client),
            peering_con=peering_con,
            platform=WebRTCPlatform(),
        )

    @staticmethod
    def _webrtc_p2p_and_firebase_peering_connections(
        config: SyftboxManagerConfig, webrtc_config: WebRTCConfig
    ) -> tuple[WebRTCP2PConnection, FirebaseDatabasePeeringConnection]:
        """The p2p and the peering connections of a client through the
        Firebase project of ``webrtc_config``, over the session that the login
        saved."""
        project = FirebaseProject.from_config(webrtc_config)
        session = FirebaseSession.from_saved(project, config.syftbox_folder)
        database = FirebaseDatabaseClient(project, session)
        signaling = FirebaseSignaling.from_project(
            project, session, database, webrtc_config.use_turn_relay
        )
        p2p_con = WebRTCP2PConnection.open_over_aiortc(
            config.email, config.syftbox_folder, signaling
        )
        peering_config = FirebaseDatabasePeeringConfig(config.email)
        return p2p_con, FirebaseDatabasePeeringConnection(peering_config, database)

    @classmethod
    def for_colab(
        cls,
        email: str,
        has_ds_role: bool = False,
        has_do_role: bool = False,
        encryption: bool | None = None,
        persist_owner_state: bool = True,
        persist_watcher_state: bool = True,
        skip_peer_on_patch_version_diff: Optional[
            bool
        ] = None,  # None: value is determined by the role
        force_ignore_peer_version: bool = False,
    ):
        manager = cls.from_config(
            SyftboxManagerConfig.for_colab(
                email=email,
                connection_router_config=ConnectionRouterConfig.one_connection(
                    GdriveConnectionConfig(email=email)
                ),
                has_ds_role=has_ds_role,
                has_do_role=has_do_role,
                encryption=encryption,
                persist_owner_state=persist_owner_state,
                persist_watcher_state=persist_watcher_state,
                skip_peer_on_patch_version_diff=skip_peer_on_patch_version_diff,
                force_ignore_peer_version=force_ignore_peer_version,
            )
        )
        return manager

    @classmethod
    def for_jupyter(
        cls,
        email: str,
        has_ds_role: bool = False,
        has_do_role: bool = False,
        token_path: Path | None = None,
        encryption: bool | None = None,
        persist_owner_state: bool = True,
        persist_watcher_state: bool = True,
        skip_peer_on_patch_version_diff: Optional[
            bool
        ] = None,  # None: value is determined by the role
        force_ignore_peer_version: bool = False,
    ):
        drive_config = GdriveConnectionConfig(email=email, token_path=token_path)
        manager = cls.from_config(
            SyftboxManagerConfig.for_jupyter(
                email=email,
                connection_router_config=ConnectionRouterConfig.one_connection(
                    drive_config
                ),
                has_ds_role=has_ds_role,
                has_do_role=has_do_role,
                encryption=encryption,
                persist_owner_state=persist_owner_state,
                persist_watcher_state=persist_watcher_state,
                skip_peer_on_patch_version_diff=skip_peer_on_patch_version_diff,
                force_ignore_peer_version=force_ignore_peer_version,
            )
        )
        return manager

    @classmethod
    def _pair_with_google_drive_testing_connection(
        cls,
        do_email: str,
        ds_email: str,
        do_token_path: Path,
        ds_token_path: Path,
        base_path1: str | None = None,
        base_path2: str | None = None,
        add_peers: bool = True,
        load_peers: bool = False,
        use_in_memory_cache: bool = True,
        persist_owner_state: bool = True,
        clear_caches: bool = True,
        check_versions: bool = False,
        collection_specs: list["CollectionSyncSpec"] | None = None,
    ):
        receiver_config = SyftboxManagerConfig.for_google_drive_testing_connection(
            email=do_email,
            syftbox_folder=base_path1,
            use_in_memory_cache=use_in_memory_cache,
            persist_owner_state=persist_owner_state,
            token_path=do_token_path,
            has_ds_role=False,
            has_do_role=True,
            check_versions=check_versions,
            collection_specs=collection_specs,
        )

        receiver_manager = cls.from_config(receiver_config)

        sender_config = SyftboxManagerConfig.for_google_drive_testing_connection(
            email=ds_email,
            syftbox_folder=base_path2,
            use_in_memory_cache=use_in_memory_cache,
            persist_owner_state=persist_owner_state,
            token_path=ds_token_path,
            has_ds_role=True,
            has_do_role=False,
            check_versions=check_versions,
            collection_specs=collection_specs,
        )
        sender_manager = cls.from_config(sender_config)

        # Write version files if version checking is enabled
        if check_versions:
            sender_manager.peer_manager.write_own_peer_info()
            receiver_manager.peer_manager.write_own_peer_info()

        # this makes sure that when we write a file as sender, the inactive file watcher picks it up
        sender_manager.file_writer.add_callback(
            "write_file",
            sender_manager.datasite_watcher_syncer.on_file_change,
        )

        # this makes sure that when we receive a message, the handler is called
        # receiver_manager.proposed_file_change_puller.add_callback(
        #     "on_proposed_filechange_receive",
        #     receiver_manager.datasite_owner_syncer.handle_proposed_filechange_event,
        # )
        # this make sure that when the receiver writes a file to disk,
        # the file watcher picks it up
        # we use the underscored method to allow for monkey patching
        receiver_manager.datasite_owner_syncer.event_cache.add_callback(
            "on_event_local_write",
            receiver_manager.job_file_change_handler._handle_file_change,
        )

        if clear_caches:
            receiver_manager._clear_caches()
            sender_manager._clear_caches()

        if add_peers:
            # The pair starts from empty syftboxes, so neither side counts the
            # other as connected at start.
            for manager in (sender_manager, receiver_manager):
                manager.peer_manager.forget_states_at_start()
            # DS creates peer request
            sender_manager.add_peer(receiver_manager.email, sync=False)
            # The changes feed of the DO may not show the request yet.
            receiver_manager.approve_peer_request(
                sender_manager.email, peer_must_exist=False
            )
            # Each side needs the other's folders and policy before it sends.
            sender_manager.wait_until_peered(
                receiver_manager.email, poll_interval=TEST_PAIR_POLL_INTERVAL
            )
            receiver_manager.wait_until_peered(
                sender_manager.email, poll_interval=TEST_PAIR_POLL_INTERVAL
            )
        if load_peers:
            receiver_manager.load_peers()
            sender_manager.load_peers()

        # create inbox folder
        return sender_manager, receiver_manager

    @classmethod
    def pair_with_mock_drive_service_connection(
        cls,
        email1: str | None = None,
        email2: str | None = None,
        base_path1: str | None = None,
        base_path2: str | None = None,
        sync_automatically: bool = False,
        add_peers: bool = True,
        use_in_memory_cache: bool = True,
        persist_owner_state: bool = True,
        check_versions: bool = False,
        encryption: bool = False,
        collection_specs: list["CollectionSyncSpec"] | None = None,
        ds_encryption_policy: EncryptionPolicy | None = None,
        do_encryption_policy: EncryptionPolicy | None = None,
    ):
        """Create a pair of managers using mock Google Drive services for testing.

        This creates managers that use the actual Google Drive code but with
        mock services instead of real Google Drive API calls. This allows testing
        the full GDrive code path without network calls.

        Args:
            email1: Email for the DO manager (defaults to random)
            email2: Email for the DS manager (defaults to random)
            base_path1: Base path for DO manager (defaults to temp dir)
            base_path2: Base path for DS manager (defaults to temp dir)
            sync_automatically: Whether to sync when DS sends changes
            add_peers: Whether to automatically add and approve peers
            use_in_memory_cache: Whether to use in-memory caches
            persist_owner_state: Whether the DO keeps restorable owner state
            check_versions: Whether to check protocol/client versions
            encryption: Require encryption on both sides
            ds_encryption_policy: Policy of the DS; overrides ``encryption``
            do_encryption_policy: Policy of the DO; overrides ``encryption``

        Returns:
            Tuple of (ds_manager, do_manager)
        """
        do_config, ds_config = SyftboxManager._mock_pair_configs(
            email1=email1,
            email2=email2,
            base_path1=base_path1,
            base_path2=base_path2,
            use_in_memory_cache=use_in_memory_cache,
            persist_owner_state=persist_owner_state,
            check_versions=check_versions,
            encryption=encryption,
            collection_specs=collection_specs,
            ds_encryption_policy=ds_encryption_policy,
            do_encryption_policy=do_encryption_policy,
        )
        do_connections, ds_connections = SyftboxManager._mock_drive_connections(
            do_config, ds_config
        )
        return cls._test_pair(
            do_config, do_connections, ds_config, ds_connections, add_peers
        )

    @classmethod
    def pair_with_mock_drive_and_mock_webrtc_connection(
        cls, **kwargs: Any
    ) -> tuple["SyftboxManager", "SyftboxManager"]:
        """Like ``pair_with_mock_drive_service_connection``, with the same
        arguments, but messages go over ``WebRTCP2PConnection`` on both sides,
        joined by ``FakePeerConnections``. The mock Drive still does peering,
        datasets and storage."""
        network = FakeNetwork()
        return cls._mock_drive_and_webrtc_pair(
            lambda: FakePeerConnections(network), **kwargs
        )

    @classmethod
    def pair_with_mock_drive_and_local_webrtc_connection(
        cls, **kwargs: Any
    ) -> tuple["SyftboxManager", "SyftboxManager"]:
        """Like ``pair_with_mock_drive_and_mock_webrtc_connection``, but over a
        real aiortc data channel on this machine. Needs the ``webrtc`` extra;
        ``close()`` both p2p connections when done."""
        # Imported here: aiortc is an optional extra.
        from syft.sync.connections.webrtc.real.aiortc_peer_connections import (
            AiortcPeerConnections,
        )

        signaling = LocalSignaling()
        return cls._mock_drive_and_webrtc_pair(
            lambda: AiortcPeerConnections(signaling),
            **kwargs,
        )

    @classmethod
    def _mock_drive_and_webrtc_pair(
        cls,
        make_peer_connections: Callable[[], PeerConnections],
        add_peers: bool = True,
        **config_kwargs: Any,
    ) -> tuple["SyftboxManager", "SyftboxManager"]:
        """(ds_manager, do_manager) over one mock Drive, their p2p replaced by a
        ``WebRTCP2PConnection`` on each side. With ``add_peers``, the approval
        gives both sides their peers, and the two connect."""
        do_config, ds_config = cls._mock_pair_configs(**config_kwargs)
        do_connections, ds_connections = cls._mock_drive_connections(
            do_config, ds_config
        )
        do_p2p = WebRTCP2PConnection(do_config.email, do_config.syftbox_folder)
        ds_p2p = WebRTCP2PConnection(ds_config.email, ds_config.syftbox_folder)
        do_p2p.open(make_peer_connections())
        ds_p2p.open(make_peer_connections())
        return cls._test_pair(
            do_config,
            do_connections.model_copy(update={"p2p_con": do_p2p}),
            ds_config,
            ds_connections.model_copy(update={"p2p_con": ds_p2p}),
            add_peers,
        )

    @staticmethod
    def _mock_pair_configs(
        email1: str | None = None,
        email2: str | None = None,
        base_path1: str | None = None,
        base_path2: str | None = None,
        use_in_memory_cache: bool = True,
        persist_owner_state: bool = True,
        check_versions: bool = False,
        encryption: bool = False,
        collection_specs: list["CollectionSyncSpec"] | None = None,
        ds_encryption_policy: EncryptionPolicy | None = None,
        do_encryption_policy: EncryptionPolicy | None = None,
    ) -> tuple[SyftboxManagerConfig, SyftboxManagerConfig]:
        """The configs of a DO and a DS for a test pair."""
        default_policy = EncryptionPolicy.from_bool(encryption)
        shared = dict(
            use_in_memory_cache=use_in_memory_cache,
            persist_owner_state=persist_owner_state,
            check_versions=check_versions,
            collection_specs=collection_specs,
        )
        do_config = SyftboxManagerConfig._base_config_for_testing(
            email=email1,
            syftbox_folder=base_path1,
            has_ds_role=False,
            has_do_role=True,
            encryption_policy=do_encryption_policy or default_policy,
            **shared,
        )
        ds_config = SyftboxManagerConfig._base_config_for_testing(
            email=email2,
            syftbox_folder=base_path2,
            has_ds_role=True,
            has_do_role=False,
            encryption_policy=ds_encryption_policy or default_policy,
            **shared,
        )
        return do_config, ds_config

    @staticmethod
    def _mock_drive_connections(
        do_config: SyftboxManagerConfig, ds_config: SyftboxManagerConfig
    ) -> tuple[Connections, Connections]:
        """The connections of both managers over one mock Drive."""
        do_cached_client, ds_cached_client = mock_drive_service.pair_with_mock_service(
            do_config.email, ds_config.email
        )
        return (
            SyftboxManager._drive_connections(do_cached_client),
            SyftboxManager._drive_connections(ds_cached_client),
        )

    @classmethod
    def _test_pair(
        cls,
        do_config: SyftboxManagerConfig,
        do_connections: Connections,
        ds_config: SyftboxManagerConfig,
        ds_connections: Connections,
        add_peers: bool,
    ) -> tuple["SyftboxManager", "SyftboxManager"]:
        """(ds_manager, do_manager) built on these connections, with the
        callbacks a test pair needs and both version files published."""
        do_manager = cls.from_config(do_config, do_connections)
        ds_manager = cls.from_config(ds_config, ds_connections)
        # DS -> DO: a written file is proposed to the DO
        ds_manager.file_writer.add_callback(
            "write_file", ds_manager.datasite_watcher_syncer.on_file_change
        )
        # The DO handles job files as they are written
        do_manager.datasite_owner_syncer.event_cache.add_callback(
            "on_event_local_write",
            do_manager.job_file_change_handler._handle_file_change,
        )
        ds_manager.peer_manager.write_own_peer_info()
        do_manager.peer_manager.write_own_peer_info()
        if add_peers:
            SyftboxManager._approve_test_peers(ds_manager, do_manager)
        return ds_manager, do_manager

    @staticmethod
    def _approve_test_peers(
        ds_manager: "SyftboxManager", do_manager: "SyftboxManager"
    ) -> None:
        """The DS asks the DO to peer, and the DO approves."""
        ds_manager.add_peer(do_manager.email, sync=False)
        do_manager.load_peers()
        do_manager.approve_peer_request(ds_manager.email)
        # The DS sees the DO's accepted state and its advertised VersionInfo
        # (incl. syft_client_install_source).
        ds_manager.load_peers()

    def add_peer(
        self,
        peer_email: str,
        force: bool = False,
        verbose: bool = True,
        sync: bool = True,
    ):
        """Add a peer. Delegates to PeerManager, then gives the approved peers to
        the connections, opens a channel to the new peer if it is approved, and
        sets up the watcher state of each new syncable peer."""
        peer_email = lowercase_email(peer_email)
        self.peer_manager.add_peer(peer_email, force=force, verbose=verbose)
        approved_emails = self._accept_approved_peers()
        if peer_email in approved_emails:
            self._connection_router.maybe_connect_to_peers([peer_email])
        if self.has_ds_role:
            self._init_new_watcher_peer_states()
        self._emit_peers_loaded()
        if self.has_do_role:
            self._post_approve_peer_do(peer_email)
        if sync:
            self.sync()

    def push_job_files(self, job_dir: Path):
        file_paths = [Path(p) for p in job_dir.rglob("*") if p.is_file()]
        relative_file_paths = [p.relative_to(self.syftbox_folder) for p in file_paths]
        for rel in relative_file_paths:
            # job_dir lives under <syftbox>/<owning_email>/...; strip the email
            # component to get a datasite-relative path for the filter check.
            datasite_rel = Path(*rel.parts[1:]) if len(rel.parts) > 1 else rel
            if not is_normal_syncable_path(datasite_rel):
                logger.warning(f"push_job_files: pushing non-syncable path {rel}")

        # One call, so the whole job is saved as one push to its datasite.
        self.datasite_watcher_syncer.push_file_changes(relative_file_paths)

    # --- collection operations (used by the product layer) ---

    def create_collection_folder(self, prefix: str, tag: str, content_hash: str) -> str:
        """Create the owner-side folder for a collection. Delegates to ConnectionRouter."""
        return self._connection_router.owner_create_collection_folder(
            prefix, tag=tag, content_hash=content_hash, owner_email=self.email
        )

    def upload_collection_files(
        self,
        prefix: str,
        tag: str,
        content_hash: str,
        files: dict[str, bytes],
        recipient_email: str | None = None,
    ) -> None:
        """Upload a collection's files. Delegates to ConnectionRouter."""
        self._connection_router.owner_upload_collection_files(
            prefix, tag, content_hash, files, recipient_email=recipient_email
        )

    def share_collection(
        self, prefix: str, tag: str, content_hash: str, users: list[str]
    ) -> None:
        """Share a collection with specific users. Delegates to ConnectionRouter."""
        self._connection_router.owner_share_collection(prefix, tag, content_hash, users)

    def tag_collection_as_any(self, prefix: str, tag: str, content_hash: str) -> None:
        """Mark a collection as shared with "any". Delegates to ConnectionRouter."""
        self._connection_router.owner_tag_collection_as_any(prefix, tag, content_hash)

    def delete_collection(self, prefix: str, tag: str) -> None:
        """Delete a collection. Delegates to ConnectionRouter."""
        self._connection_router.owner_delete_collection(prefix, tag)

    def delete_file_by_id(self, file_id: str) -> None:
        """Delete a backend file/folder by id. Delegates to ConnectionRouter."""
        self._connection_router.delete_file_by_id(file_id)

    @contextmanager
    def sync_file_lock(self):
        lock_path = self.syftbox_folder / ".sync.lock"
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        lock_path.touch(exist_ok=True)
        with open(lock_path, "r") as lock_handle:
            try:
                try:
                    fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    logger.info(f"Waiting for sync lock for {self.email}...")
                    fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX)
                    logger.info(f"Sync lock acquired for {self.email}")
                yield
            finally:
                fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)

    def sync(
        self,
        auto_checkpoint: bool = True,
        checkpoint_threshold: int = DEFAULT_CHECKPOINT_EVENT_THRESHOLD,
        auto_compact: bool = True,
        compact_threshold: int = MIN_MESSAGES_COMPACT,
        force_download_peer_state: bool = False,
        ignore_peer_version: bool = False,
    ):
        """
        Sync local state with the peers.

        A WebRTC failure in the background since the last sync, such as a
        failed connect to one peer, is logged as an error. It does not fail
        the sync, nor a call that syncs inside, such as ``create_dataset()``.

        Args:
            auto_checkpoint: If True, automatically create checkpoint when
                            event count exceeds threshold (DO only). Has no
                            effect when this manager was built with
                            persist_owner_state=False, which keeps no
                            checkpoints at all.
            checkpoint_threshold: Create checkpoint when events >= this value.
            auto_compact: If True, after each DO sync, compact each peer's
                          outbox if it holds at least `compact_threshold`
                          message files (DO only).
            compact_threshold: Compact a peer's outbox when message-file
                          count >= this value.
            force_download_peer_state: If True, re-fetch SYFT_peers.json
                          from Drive instead of using the cached copy. Use
                          from background daemons (e.g. syft-bg) where a
                          separate process may have updated the file.
        """
        with self.sync_file_lock():
            self.peer_manager.check_encryption_policy()
            self.load_peers(force_download=force_download_peer_state)
            if self.has_do_role:
                peer_emails = [peer.email for peer in self.peer_manager.approved_peers]
                compatible_emails = (
                    self.peer_manager.get_compatible_peer_emails_for_syncing(
                        peer_emails,
                        ignore_peer_version=ignore_peer_version,
                    )
                )
                self.datasite_owner_syncer.sync(compatible_emails)
                if auto_compact:
                    for peer_email in compatible_emails:
                        self.datasite_owner_syncer.compact_outbox_if_needed(
                            peer_email, min_messages=compact_threshold
                        )
                if auto_checkpoint and self.datasite_owner_syncer.persist_owner_state:
                    self.try_create_checkpoint(checkpoint_threshold)

            if self.has_ds_role:
                peer_emails = [peer.email for peer in self.peer_manager.syncable_peers]
                self.peer_manager.warn_if_all_peers_incompatible(peer_emails)
                # Upload before the pull: the send queue holds paths, and the
                # pull can overwrite a saved file before its upload reads it.
                # The pull still runs when the upload raises.
                try:
                    self.datasite_watcher_syncer.sync_up()
                finally:
                    self.datasite_watcher_syncer.sync_down(peer_emails)

            # A failed connect to one peer must not fail a caller that syncs
            # inside, such as create_dataset().
            try:
                self._connection_router.maybe_raise_background_errors()
            except ConnectionError as error:
                logger.error(str(error))

    def load_peers(self, force_download: bool = False):
        """Load peers from connection router. Delegates to PeerManager, then
        gives the approved peers to the connections, opens a channel to each of
        them that has none, and sets up the watcher state of each new syncable
        peer, restoring the state it saved when the DS saves its state.

        Each sync runs this, so it also reconnects: over WebRTC, nothing else
        opens a channel again after it drops, or after its peer comes back
        online.

        Args:
            force_download: If True, re-fetch SYFT_peers.json from Drive
                instead of using the cached copy.
        """
        cast(PeerManager, self.peer_manager).load_peers(force_download=force_download)
        approved_emails = self._accept_approved_peers()
        self._connection_router.maybe_connect_to_peers(approved_emails)
        if self.has_ds_role:
            self._init_new_watcher_peer_states()
        self._emit_peers_loaded()

    def _init_new_watcher_peer_states(self) -> None:
        """Set up the watcher state of each syncable peer that has none yet,
        restoring the state it saved when the DS saves its state."""
        watcher_cache = self.datasite_watcher_syncer.datasite_watcher_cache
        new_peer_emails = [
            peer.email
            for peer in self.peer_manager.syncable_peers
            if not watcher_cache.has_peer_state(peer.email)
        ]
        if new_peer_emails:
            watcher_cache.init_peer_states(new_peer_emails)

    def _check_peer_request_exists(self, email: str) -> bool:
        """Check if a peer request exists. Delegates to PeerManager."""
        return self.peer_manager.check_peer_request_exists(email)

    def approve_peer_request(
        self,
        email_or_peer: str | Peer,
        verbose: bool = True,
        peer_must_exist: bool = True,
    ):
        """Approve a pending peer request, give the approved peers to the
        connections, and open a channel to the new peer. Delegates to
        PeerManager."""
        peer_email = _peer_email_of(email_or_peer)
        self.peer_manager.approve_peer_request(
            peer_email, verbose=verbose, peer_must_exist=peer_must_exist
        )
        self._accept_approved_peers()
        self._connection_router.maybe_connect_to_peers([peer_email])
        self._post_approve_peer_do(peer_email)

    def _post_approve_peer_do(self, email_or_peer: str | Peer):
        peer_email = (
            email_or_peer if isinstance(email_or_peer, str) else email_or_peer.email
        )
        self._emit_peers_loaded()
        self._emit("peer_approved", peer_email)

    def _accept_approved_peers(self) -> list[str]:
        """Give the connections the approved peers, the only peers this client
        exchanges messages with, and return their emails."""
        approved_emails = [peer.email for peer in self.peer_manager.approved_peers]
        self._connection_router.accept_peers(approved_emails)
        return approved_emails

    def _emit_peers_loaded(self) -> None:
        self._emit("peers_loaded")

    def reject_peer_request(self, email_or_peer: str | Peer):
        """Reject a pending peer request. Delegates to PeerManager.

        The DO resets the peer's delivery view, so a later approval sends the
        peer every file it may read, and deletes the files it may no longer have.
        """
        peer_email = _peer_email_of(email_or_peer)
        self.peer_manager.reject_peer_request(peer_email)
        if self.has_do_role:
            self.datasite_owner_syncer.event_cache.delivery_tracker.reset(peer_email)

    def validate_peer_ready(self, peer_email: str) -> Peer:
        """Load the peers, then return ``peer_email`` if it is approved.

        Use it after peering, before the rest of a notebook runs. The rules are
        in ``PeerManager.validate_peer_ready``.

        Raises:
            PeerSetupError: ``peer_email`` is not approved.
        """
        self.load_peers()
        return self.peer_manager.validate_peer_ready(peer_email)

    def wait_until_peered(
        self,
        peer_email: str,
        timeout: float = DEFAULT_WAIT_TIMEOUT,
        poll_interval: float = DEFAULT_POLL_INTERVAL,
    ) -> Peer:
        """Wait until ``validate_peer_ready`` passes for ``peer_email``, and return the peer.

        Every ``poll_interval`` seconds it loads the peers and checks again. It
        prints why it waits, each time that reason changes.

        Raises:
            TimeoutError: the peer is not ready within ``timeout`` seconds.
            PeerSetupError: waiting cannot help, e.g. the email is not a peer.
        """
        deadline = time.monotonic() + timeout
        printed_reason = None
        while True:
            try:
                return self.validate_peer_ready(peer_email)
            except PeerNotReadyError as error:
                remaining_seconds = deadline - time.monotonic()
                if remaining_seconds <= 0:
                    raise TimeoutError(
                        f"Timed out after {timeout:g}s waiting for peer "
                        f"{peer_email}: {error}"
                    ) from error
                if str(error) != printed_reason:
                    printed_reason = str(error)
                    print(f"Waiting for {peer_email}: {printed_reason}")
                time.sleep(min(poll_interval, remaining_seconds))

    def _send_file_change(self, path: str | Path, content: str):
        self.file_writer.write_file(path, content)

    def _get_all_accepted_events_do(self) -> List[FileChangeEventsMessage]:
        """The events of the owner's state on the backend since the last full
        checkpoint, as a restore reads them."""
        return self.datasite_owner_syncer.fetch_owner_state().events_messages()

    @property
    def _connection_router(self) -> ConnectionRouter:
        # Every part holds the same router (see from_config); the peer manager
        # is the one part every manager has.
        return self.peer_manager.connection_router

    @property
    def _peer_store(self) -> PeerStore:
        return self._connection_router.peer_store

    def reset_all_connection_caches(self):
        """Reset the Drive caches of the manager's one connection router."""
        self._connection_router.reset_caches()

    def _clear_caches(self):
        if self.datasite_owner_syncer is not None:
            self.datasite_owner_syncer.event_cache.clear_cache()
        if self.datasite_watcher_syncer is not None:
            self.datasite_watcher_syncer.datasite_watcher_cache.clear_cache()
        self.peer_manager.clear_caches()

    def _wait_and_report_peers_without_receipts(self) -> None:
        """Wait for the receipts of the delete events, and name the peers that
        did not confirm them. Over WebRTC, the reset deletes the outgoing queue,
        so such a peer never gets the events."""
        peers_without_receipts = self._connection_router.wait_for_receipts(
            DELIVERY_TIMEOUT_SECONDS
        )
        if peers_without_receipts:
            print(
                f"{_ANSI_RED}These peers did not confirm the delete events within "
                f"{DELIVERY_TIMEOUT_SECONDS} s, so they keep the files of "
                f"{self.email}: {', '.join(peers_without_receipts)}{_ANSI_RESET}"
            )

    def _broadcast_delete_events(
        self,
        peer_emails: list[str],
        file_hashes: dict,
    ):
        """Broadcast is_deleted=True events for all tracked files to each peer's outbox."""
        from uuid import uuid4

        from syft.sync.utils.syftbox_utils import create_event_timestamp

        timestamp = create_event_timestamp()
        events = []
        for path in file_hashes:
            events.append(
                FileChangeEvent(
                    id=uuid4(),
                    path_in_datasite=path,
                    datasite_email=self.email,
                    content=None,
                    old_hash=file_hashes[path],
                    new_hash=None,
                    is_deleted=True,
                    submitted_timestamp=timestamp,
                    timestamp=timestamp,
                )
            )

        if not events:
            return

        msg = FileChangeEventsMessage(events=events)
        for peer_email in peer_emails:
            try:
                self._connection_router.owner_write_event_messages_to_outbox(
                    peer_email, msg
                )
            except Exception:
                pass

    def close(self) -> None:
        """Close the channels to peers of this client, and its listen on the
        signaling, in the WebRTC modes. A Drive client keeps nothing open.

        A later login of the same email in this process closes the earlier
        client by itself.

        Raises:
            ConnectionError: The signaling fails to close. The channels close
                all the same.
        """
        self._connection_router.close()

    def delete_syftbox(
        self, verbose: bool = True, broadcast_delete_events: bool = True
    ):
        """
        Delete all SyftBox state: Google Drive files, the peer list in Firebase in
        the WebRTC modes, local caches, and local folder.

        Drive moves a file that loses its folder to the root of its owner. We use
        two strategies to ensure complete cleanup:
        1. Gather all files by traversing the SyftBox folder hierarchy
        2. Find the syft-tagged files in My Drive root (orphaned files)

        Over WebRTC, the delete events wait in the outgoing queue for each peer.
        The reset waits up to ``DELIVERY_TIMEOUT_SECONDS`` for their receipts,
        then names the peers that did not confirm them: those keep the files.
        It then closes the channels and the listen on the signaling, so no peer
        message comes in after the reset. Log in again to use the email.

        Args:
            verbose: Print deletion progress.
            broadcast_delete_events: If True (default), broadcast is_deleted events
                to all approved peers before deleting. Set False for test cleanup.
        """
        # Capture state before deletion (needed for broadcast)
        peer_emails = []
        file_hashes = {}
        if broadcast_delete_events and self.has_do_role:
            peer_emails = [p.email for p in self.peer_manager.approved_peers]
            file_hashes = dict(self.datasite_owner_syncer.event_cache.file_hashes)

        start = time.time()
        deleted = self._connection_router.delete_all()
        self._connection_router.delete_peer_registry()
        if verbose:
            print(f"Deleted {deleted} files/folders in {time.time() - start:.2f}s")

        # Broadcast delete events after file deletion but before cache reset
        if broadcast_delete_events and self.has_do_role and peer_emails and file_hashes:
            self._broadcast_delete_events(peer_emails, file_hashes)
            self._wait_and_report_peers_without_receipts()
        # Else a peer message writes into the folders deleted below.
        self.close()

        # Clear in-memory caches and filesystem cache contents
        self._clear_caches()
        self.peer_manager.forget_states_at_start()
        self.reset_all_connection_caches()

        # Delete local syftbox folder and cache directories
        self._delete_local_dirs()

        print(
            f"{_ANSI_RED}Done. If you are also running syft-bg, make sure to call "
            f"syft_bg.reset() before delete_syftbox().{_ANSI_RESET}"
        )

    def _delete_local_dirs(self):
        """Delete local syftbox folder and cache directories."""
        syftbox_name = self.syftbox_folder.name
        syftbox_parent = self.syftbox_folder.parent

        dirs_to_delete = [
            self.syftbox_folder,  # main syftbox folder (datasets, private, etc.)
            syftbox_parent / f"{syftbox_name}-events",  # DO event cache
        ]
        for d in dirs_to_delete:
            if d.exists():
                shutil.rmtree(d)

    # =========================================================================
    # CHECKPOINT METHODS
    # =========================================================================

    def create_checkpoint(self):
        """
        Create a checkpoint of the current state and upload to Google Drive.

        A checkpoint is a snapshot of all files and their hashes. When logging in,
        the client will download the checkpoint instead of all historical events,
        significantly speeding up the initial sync.

        Only available for Data Owners (DO).

        Returns:
            The created Checkpoint object.

        Raises:
            ValueError: If called on a Data Scientist client.
        """
        if not self.has_do_role:
            raise ValueError("Checkpoints can only be created by Data Owners")
        with self.sync_file_lock():
            return self.datasite_owner_syncer.create_checkpoint()

    def compact_outboxes_if_needed(
        self, min_messages: int = MIN_MESSAGES_COMPACT
    ) -> dict[str, int]:
        """Merge accumulated event messages in each approved peer's outbox.

        This compacts each peer's outbox into a
        single message when it has at least `min_messages` files.

        Returns a mapping of recipient_email -> number of source messages
        compacted (0 if that peer was below threshold or skipped).
        Only available for Data Owners.
        """
        if not self.has_do_role:
            return {}
        with self.sync_file_lock():
            return {
                peer.email: self.datasite_owner_syncer.compact_outbox_if_needed(
                    peer.email, min_messages=min_messages
                )
                for peer in self.peer_manager.approved_peers
            }

    def should_create_checkpoint(
        self, threshold: int = DEFAULT_CHECKPOINT_EVENT_THRESHOLD
    ) -> bool:
        """
        Check if a checkpoint should be created based on event count.

        Args:
            threshold: Create checkpoint if events since last checkpoint >= threshold.

        Returns:
            True if checkpoint should be created.
        """
        if not self.has_do_role:
            return False
        return self.datasite_owner_syncer.should_create_checkpoint(threshold)

    def try_create_checkpoint(
        self, threshold: int = DEFAULT_CHECKPOINT_EVENT_THRESHOLD
    ):
        """
        Try to create a checkpoint if the event count exceeds the threshold.

        This is useful for automatic checkpoint creation after syncs.

        Args:
            threshold: Create checkpoint if events since last checkpoint >= threshold.

        Returns:
            The created Checkpoint, or None if not needed or not a DO.
        """
        if not self.has_do_role:
            return None
        return self.datasite_owner_syncer.try_create_checkpoint(threshold)

    def _get_all_peer_platforms(self) -> List[BasePlatform]:
        all_platforms = set(
            [plat for p in self.peer_manager.approved_peers for plat in p.platforms]
        )
        return list(all_platforms)

    def _resolve_path(self, path: str | Path) -> Path:
        return resolve_path(path, syftbox_folder=self.syftbox_folder)

    def _copy(self):
        from copy import deepcopy

        new_config = deepcopy(self.config)
        drive_service = drive_cached_client_of(
            self._connection_router.connections
        ).client.drive_service
        if isinstance(drive_service, mock_drive_service.MockDriveService):
            # A new connection to the same backing store
            cached_client = DriveCachedClient.from_service(self.email, drive_service)
            return SyftboxManager.from_config(
                new_config, SyftboxManager._drive_connections(cached_client)
            )
        return SyftboxManager.from_config(new_config)

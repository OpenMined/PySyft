"""The login of a client: prepare its config, then start it.

A login runs in three layers. Layer 1 is the API that the user calls, such as
``login_do()``. Layer 2 is ``prepare_client()``. It reads only the settings and
the environment: it calls no service, uses no file, starts no thread and asks
the user nothing. Layer 3 is ``start_client()``. It signs in to each transport
of the client, Google Drive or Firebase, with the same steps for each. Then it
checks the versions and builds the client.
"""

from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import TypeVar

from syft.sync.config.config import SyftboxSettings, settings
from syft.sync.connections.base_connection import ConnectionConfig, TransportLogin
from syft.sync.connections.config import ConnectionRouterConfig
from syft.sync.connections.drive.grdrive_config import GdriveConnectionConfig
from syft.sync.connections.webrtc.webrtc_config import WebRTCConfig
from syft.sync.environments.environment import Environment
from syft.sync.peers.peer_store import datasite_crypto_keys_path, import_key_file
from syft.sync.syftbox_manager import SyftboxManager, SyftboxManagerConfig
from syft.sync.sync.collection_spec import CollectionSyncSpec
from syft.sync.utils.print_utils import (
    print_client_connected,
    print_client_connecting,
)
from syft.sync.utils.syftbox_utils import check_env, lowercase_email

# The client that a login returns, such as a SyftRDSClient.
ClientT = TypeVar("ClientT")


class TransportMode(Enum):
    """How a client reaches its peers. The login sets it from its flags."""

    DRIVE_ONLY = "drive_only"
    WEBRTC_ONLY = "webrtc_only"
    WEBRTC_WITH_DRIVE = "webrtc_with_drive"


@dataclass(frozen=True)
class LoginTarget:
    email: str
    # The login of each connection of the client.
    connection_router_config: ConnectionRouterConfig


@dataclass(frozen=True)
class LoginConfig:
    """What a login prepares before it connects: the config of the client,
    and what the login does with the client."""

    manager_config: SyftboxManagerConfig
    # The crypto_keys.json of an earlier session. The login copies it into the
    # syftbox before it builds the client.
    key_file: str | Path | None
    sync: bool
    load_peers: bool

    def transport_logins(self) -> list[TransportLogin]:
        """Return the login of each transport of the client, the peering one
        first. Each connection config names its login class: Google Drive for
        drive_only, Firebase for webrtc_only, and both for webrtc_with_drive."""
        router_config = self.manager_config.connection_router_config
        transport_configs = [router_config.peering_con]
        for connection_config in router_config.connection_configs():
            if connection_config not in transport_configs:
                transport_configs.append(connection_config)
        return [self._transport_login(config) for config in transport_configs]

    def peering_login(self) -> TransportLogin:
        """Return the login of the transport that carries the peering, and with
        it the version file of the client."""
        router_config = self.manager_config.connection_router_config
        return self._transport_login(router_config.peering_con)

    def _transport_login(self, connection_config: ConnectionConfig) -> TransportLogin:
        return connection_config.login_class.from_config(
            connection_config,
            self.manager_config.email,
            self.manager_config.syftbox_folder,
        )


def prepare_client(
    *,
    email: str | None = None,
    token_path: str | Path | None = None,
    has_do_role: bool = False,
    has_ds_role: bool = False,
    skip_peer_on_patch_version_diff: bool | None = None,
    encryption: bool | None = None,
    key_file: str | Path | None = None,
    drive_only: bool = False,
    webrtc_only: bool = False,
    webrtc_with_drive: bool = False,
    use_webrtc_turn_relay: bool = False,
    sync: bool = True,
    load_peers: bool = True,
    collection_specs: list[CollectionSyncSpec] | None = None,
) -> LoginConfig:
    """Return the config of a login. The arguments are those of ``login_do()``
    and ``login_ds()``, with the roles of the client.

    Args:
        collection_specs: The collections that the client syncs, such as the
            datasets of syft-rds. A client whose collections go over a
            transport that carries none, such as WebRTC, registers none.

    Raises:
        ValueError: The arguments do not make a valid login. For example, two
            transport modes are True.
        NotImplementedError: A Google Drive login outside Colab has no token
            path.
    """
    mode = _transport_mode(drive_only, webrtc_only, webrtc_with_drive)
    target = _resolve_login_target(email, token_path, mode, use_webrtc_turn_relay)
    collections_config = target.connection_router_config.collections_con
    manager_config = _manager_config(
        target,
        has_do_role=has_do_role,
        has_ds_role=has_ds_role,
        skip_peer_on_patch_version_diff=skip_peer_on_patch_version_diff,
        encryption=encryption,
        collection_specs=(
            collection_specs if collections_config.carries_collections else None
        ),
    )
    return LoginConfig(manager_config, key_file, sync, load_peers)


def start_client(
    login_config: LoginConfig, wrap_engine: Callable[[SyftboxManager], ClientT]
) -> ClientT:
    """Run the steps of a login that use services and the disk, and return the
    client.

    Each transport signs in first. The version check can then delete the local
    state, and the key import replaces the keys. Both run before the build,
    because the build loads that state. The client is complete before the first
    sync, so that its handlers see the synced files.

    Args:
        wrap_engine: Builds the client that the login returns around its sync
            engine, such as ``SyftRDSClient.from_sync_engine``.
    """
    for transport_login in login_config.transport_logins():
        transport_login.sign_in()
    repair_pending = login_config.peering_login().check_versions()
    manager_config = login_config.manager_config
    _import_key_file(
        login_config.key_file, manager_config.syftbox_folder, manager_config.email
    )
    sync_engine = SyftboxManager.from_config(manager_config)
    client = wrap_engine(sync_engine)
    _init_client_login(
        sync_engine, login_config.sync, login_config.load_peers, repair_pending
    )
    return client


def _transport_mode(
    drive_only: bool, webrtc_only: bool, webrtc_with_drive: bool
) -> TransportMode:
    """Return the transport mode that the login flags select. With no flag
    set, it is ``DRIVE_ONLY``.

    Raises:
        ValueError: More than one flag is True.
    """
    is_set_by_mode = {
        TransportMode.DRIVE_ONLY: drive_only,
        TransportMode.WEBRTC_ONLY: webrtc_only,
        TransportMode.WEBRTC_WITH_DRIVE: webrtc_with_drive,
    }
    chosen_modes = [mode for mode, is_set in is_set_by_mode.items() if is_set]
    if len(chosen_modes) > 1:
        chosen_names = ", ".join(mode.value for mode in chosen_modes)
        raise ValueError(
            "Log in with one transport mode only: pass True to one of "
            f"drive_only, webrtc_only and webrtc_with_drive, got {chosen_names}"
        )
    return chosen_modes[0] if chosen_modes else TransportMode.DRIVE_ONLY


def _resolve_login_target(
    email: str | None,
    token_path: str | Path | None,
    mode: TransportMode,
    use_webrtc_turn_relay: bool,
) -> LoginTarget:
    """Resolve what a login connects to.

    Raises:
        ValueError: ``email`` is None. Or ``mode`` is ``WEBRTC_ONLY``, and
            ``token_path`` is set. Or ``use_webrtc_turn_relay`` is True, and
            ``mode`` is ``DRIVE_ONLY``.
        NotImplementedError: ``mode`` uses Google Drive, and outside Colab no
            token path is given or set.
    """
    if mode == TransportMode.DRIVE_ONLY and use_webrtc_turn_relay:
        raise ValueError(
            "use_webrtc_turn_relay=True needs webrtc_only or webrtc_with_drive: "
            "a Google Drive login uses no TURN relay."
        )
    if email is None:
        raise ValueError(
            "A login needs an email: pass email=... to login_do() or login_ds()."
        )
    email = lowercase_email(email)
    if mode == TransportMode.WEBRTC_ONLY:
        if token_path is not None:
            raise ValueError(
                f"A webrtc_only login takes no token_path, got {token_path!r}"
            )
        webrtc_config = _webrtc_config_from_settings(use_webrtc_turn_relay)
        return LoginTarget(email, ConnectionRouterConfig.one_connection(webrtc_config))
    drive_config = GdriveConnectionConfig(
        email=email, token_path=_drive_token_path(token_path)
    )
    if mode == TransportMode.DRIVE_ONLY:
        return LoginTarget(email, ConnectionRouterConfig.one_connection(drive_config))
    webrtc_with_drive_router_config = ConnectionRouterConfig.webrtc_with_drive(
        _webrtc_config_from_settings(use_webrtc_turn_relay), drive_config
    )
    return LoginTarget(email, webrtc_with_drive_router_config)


def _drive_token_path(token_path: str | Path | None) -> str | Path | None:
    """Return the token path of a Google Drive login. In Jupyter, take the one
    in the settings when none is given. On Colab, None lets Drive use the
    Google login of the notebook.

    Raises:
        NotImplementedError: In Jupyter, no token path is given or set.
    """
    env = check_env()
    if env == Environment.COLAB:
        return token_path
    if env == Environment.JUPYTER:
        token_path = token_path or settings.token_path
        if not token_path:
            raise NotImplementedError(
                "Running outside Colab: pass token_path=... to login_do()/login_ds(). "
                "See docs/auth.md to create a token (about 15 minutes)."
            )
        return token_path
    raise ValueError(f"Environment {env} not supported")


def _webrtc_config_from_settings(use_turn_relay: bool) -> WebRTCConfig:
    """Return the Firebase project in the settings, with the TURN relay on if
    ``use_turn_relay``. Each login reads the settings again, so a setting made
    after syft was imported counts.
    """
    firebase_settings = SyftboxSettings()
    return WebRTCConfig(
        firebase_project_id=firebase_settings.firebase_project_id,
        firebase_api_key=firebase_settings.firebase_api_key,
        firebase_emulator_host=firebase_settings.firebase_emulator_host,
        use_turn_relay=use_turn_relay,
    )


def _manager_config(target: LoginTarget, **config_kwargs) -> SyftboxManagerConfig:
    """The config of a manager that logs in to ``target``, on Colab or in
    Jupyter."""
    if check_env() == Environment.COLAB:
        return SyftboxManagerConfig.for_colab(
            email=target.email,
            connection_router_config=target.connection_router_config,
            **config_kwargs,
        )
    return SyftboxManagerConfig.for_jupyter(
        email=target.email,
        connection_router_config=target.connection_router_config,
        **config_kwargs,
    )


def _import_key_file(
    key_file: str | Path | None, syftbox_folder: Path, email: str
) -> None:
    """Copy ``key_file``, the key file of an earlier session, into the datasite of ``email``.

    Call it before the client is built, so that the client loads these keys.
    """
    if key_file is not None:
        import_key_file(
            key_file, datasite_crypto_keys_path(syftbox_folder, email), email
        )


def _init_client_login(
    client: SyftboxManager,
    sync: bool,
    load_peers: bool,
    repair_pending: bool = False,
) -> SyftboxManager:
    """Common post-creation initialization: write version, sync, load peers.

    `repair_pending` says that a version mismatch kept the data, so the state
    still needs a repair. The repair is lazy: the client adopts a Drive folder
    when it first looks that folder up, and a cache resets when it is read. A
    sync does all of that at once, so this function reports whether one runs.
    """
    print_client_connecting(client.email)
    # Write the version file on both sides. A local-only write leaves the remote
    # file at the version that first created it. Two things then break: the
    # login mismatch check reads that stale file and prompts at every login, and
    # a peer reads it to select a job or dataset protocol version for us.
    client.peer_manager.write_own_peer_info()

    if repair_pending:
        if sync:
            print(
                "Repairing the state now. Drive folders of an earlier client "
                "version are adopted, and caches and checkpoints rebuild "
                "themselves.\n"
            )
        else:
            print(
                "Warning: the state is not repaired yet, because this login "
                "does not sync. Drive folders of an earlier client version are "
                "adopted, and caches and checkpoints rebuild themselves, at the "
                "first sync. Call client.sync() to do it now.\n"
            )

    if sync:
        client.sync()
    if load_peers:
        client.load_peers()
    print_client_connected(client)
    return client

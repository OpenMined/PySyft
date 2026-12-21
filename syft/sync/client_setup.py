"""Prepare a login: build the config of the client, and check the arguments.

A login runs in three layers. Layer 1 is the API that the user calls, such as
``login_do()``. Layer 2 is this module. It reads only the settings and the
environment: it calls no service, uses no file, starts no thread and asks the
user nothing. Layer 3 connects the client to its services, such as Google Drive
and Firebase.
"""

from dataclasses import dataclass
from enum import Enum
from pathlib import Path

from syft.sync.config.config import SyftboxSettings, settings
from syft.sync.connections.config import ConnectionRouterConfig
from syft.sync.connections.drive.grdrive_config import GdriveConnectionConfig
from syft.sync.connections.webrtc.webrtc_config import WebRTCConfig
from syft.sync.environments.environment import Environment
from syft.sync.syftbox_manager import SyftboxManagerConfig
from syft.sync.utils.syftbox_utils import check_env, lowercase_email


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
class ClientSetup:
    """What a login prepares before it connects: the config of the client,
    and what the login does with the client."""

    manager_config: SyftboxManagerConfig
    # The crypto_keys.json of an earlier session. The login copies it into the
    # syftbox before it builds the client.
    key_file: str | Path | None
    sync: bool
    load_peers: bool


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
) -> ClientSetup:
    """Return the setup of a login. The arguments are those of ``login_do()``
    and ``login_ds()``, with the roles of the client.

    Raises:
        ValueError: The arguments do not make a valid login. For example, two
            transport modes are True.
        NotImplementedError: A Google Drive login outside Colab has no token
            path.
    """
    mode = _transport_mode(drive_only, webrtc_only, webrtc_with_drive)
    target = _resolve_login_target(email, token_path, mode, use_webrtc_turn_relay)
    manager_config = _manager_config(
        target,
        has_do_role=has_do_role,
        has_ds_role=has_ds_role,
        skip_peer_on_patch_version_diff=skip_peer_on_patch_version_diff,
        encryption=encryption,
    )
    return ClientSetup(manager_config, key_file, sync, load_peers)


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
        ValueError: ``mode`` is ``WEBRTC_ONLY``, and ``email`` is None or
            ``token_path`` is set. Or ``use_webrtc_turn_relay`` is True, and
            ``mode`` is ``DRIVE_ONLY``.
    """
    if mode == TransportMode.DRIVE_ONLY and use_webrtc_turn_relay:
        raise ValueError(
            "use_webrtc_turn_relay=True needs webrtc_only or webrtc_with_drive: "
            "a Google Drive login uses no TURN relay."
        )
    if mode == TransportMode.WEBRTC_ONLY:
        if email is None:
            raise ValueError("A webrtc_only login needs an email.")
        if token_path is not None:
            raise ValueError(
                f"A webrtc_only login takes no token_path, got {token_path!r}"
            )
        webrtc_router_config = ConnectionRouterConfig.one_connection(
            _webrtc_config_from_settings(use_webrtc_turn_relay)
        )
        return LoginTarget(lowercase_email(email), webrtc_router_config)
    email, token_path = _resolve_login_params(email, token_path)
    drive_config = GdriveConnectionConfig(email=email, token_path=token_path)
    if mode == TransportMode.DRIVE_ONLY:
        return LoginTarget(email, ConnectionRouterConfig.one_connection(drive_config))
    webrtc_with_drive_router_config = ConnectionRouterConfig.webrtc_with_drive(
        _webrtc_config_from_settings(use_webrtc_turn_relay), drive_config
    )
    return LoginTarget(email, webrtc_with_drive_router_config)


def _resolve_login_params(
    email: str | None, token_path: str | Path | None
) -> tuple[str, str | Path | None]:
    """Check the email and the token path of a Google Drive login. In Jupyter,
    take the token path from the settings when none is given."""
    env = check_env()

    if env == Environment.COLAB:
        if email is None:
            raise ValueError("Email is required for Colab login")
    elif env == Environment.JUPYTER:
        token_path = token_path or settings.token_path
        if not token_path:
            raise NotImplementedError(
                "Running outside Colab: pass token_path=... to login_do()/login_ds(). "
                "See docs/auth.md to create a token (about 15 minutes)."
            )
        if email is None:
            raise ValueError("Email is required for Jupyter login")
    else:
        raise ValueError(f"Environment {env} not supported")

    return lowercase_email(email), token_path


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

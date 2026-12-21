"""Entry points for the Remote Data Science product.

    from syft_rds import login_do
    rds_client = login_do(email, token_path)
    rds_client.datasets
    rds_client.jobs

These build a composed ``SyftRDSClientConfig`` (which owns the sync + job +
dataset sub-configs), construct a self-contained ``SyftRDSClient`` from it
"""

from __future__ import annotations

from pathlib import Path

from syft.sync.client_setup import (
    ClientSetup,
    _import_key_file,
    _init_client_login,
    _resolve_login_target,
    _transport_mode,
)
from syft.sync.environments.environment import Environment
from syft.sync.login import _maybe_fetch_colab_email
from syft.sync.utils.syftbox_utils import check_env
from syft_rds.client import SyftRDSClient
from syft_rds.config import SyftRDSClientConfig


def _login(
    *,
    email: str | None,
    token_path: str | Path | None,
    sync: bool,
    load_peers: bool,
    skip_peer_on_patch_version_diff: bool | None,
    has_do_role: bool,
    has_ds_role: bool,
    encryption: bool | None = None,
    key_file: str | Path | None = None,
    drive_only: bool = False,
    webrtc_only: bool = False,
    webrtc_with_drive: bool = False,
    use_webrtc_turn_relay: bool = False,
) -> SyftRDSClient:
    """Shared RDS login.

    Mirrors the pre-split ``syft`` login flow: detect the environment,
    resolve login params
    """
    mode = _transport_mode(drive_only, webrtc_only, webrtc_with_drive)
    email = _maybe_fetch_colab_email(email, webrtc_only)
    target = _resolve_login_target(email, token_path, mode, use_webrtc_turn_relay)

    if check_env() == Environment.COLAB:
        config = SyftRDSClientConfig.for_colab(
            email=target.email,
            connection_router_config=target.connection_router_config,
            has_do_role=has_do_role,
            has_ds_role=has_ds_role,
            skip_peer_on_patch_version_diff=skip_peer_on_patch_version_diff,
            encryption=encryption,
        )
    else:
        config = SyftRDSClientConfig.for_jupyter(
            email=target.email,
            connection_router_config=target.connection_router_config,
            has_do_role=has_do_role,
            has_ds_role=has_ds_role,
            skip_peer_on_patch_version_diff=skip_peer_on_patch_version_diff,
            encryption=encryption,
        )

    setup = ClientSetup(config.sync, key_file, sync, load_peers)
    for transport_login in setup.transport_logins():
        transport_login.sign_in()
    repair_pending = setup.peering_login().check_versions()
    _import_key_file(key_file, config.sync.syftbox_folder, target.email)
    client = SyftRDSClient.from_config(config)
    _init_client_login(
        client.sync_engine,
        sync=sync,
        load_peers=load_peers,
        repair_pending=repair_pending,
    )
    return client


def login_do(
    email: str | None = None,
    token_path: str | Path | None = None,
    *,
    sync: bool = True,
    load_peers: bool = True,
    skip_peer_on_patch_version_diff: bool | None = None,
    encryption: bool | None = None,
    key_file: str | Path | None = None,
    drive_only: bool = False,
    webrtc_only: bool = False,
    webrtc_with_drive: bool = False,
    use_webrtc_turn_relay: bool = False,
) -> SyftRDSClient:
    """Log in as a DO and return a self-contained RDS client.

    Pass True to at most one transport mode. With none, the client uses
    Google Drive only. The WebRTC modes use OpenMined's Firebase project, or
    the project that ``SYFT_FIREBASE_PROJECT_ID`` and ``SYFT_FIREBASE_API_KEY``
    name. Their first login on a machine sends a sign-in link to the email.

    Args:
        drive_only: Sync over Google Drive only.
        webrtc_only: Sync over WebRTC and Firebase, with no Google Drive.
            Datasets do not work in this mode yet.
        webrtc_with_drive: Send messages over WebRTC and Firebase, and
            keep the stores and the datasets on Google Drive.
        use_webrtc_turn_relay: In the WebRTC modes, connect through the TURN
            relay of the Firebase project when no direct path works. Off by
            default, so that no client uses the relay by accident. Of two
            peers, the one whose email sorts first starts the connection, and
            only its flag counts. So both peers should pass True.
    """
    return _login(
        email=email,
        token_path=token_path,
        sync=sync,
        load_peers=load_peers,
        skip_peer_on_patch_version_diff=skip_peer_on_patch_version_diff,
        encryption=encryption,
        key_file=key_file,
        drive_only=drive_only,
        webrtc_only=webrtc_only,
        webrtc_with_drive=webrtc_with_drive,
        use_webrtc_turn_relay=use_webrtc_turn_relay,
        has_do_role=True,
        has_ds_role=False,
    )


def login_ds(
    email: str | None = None,
    token_path: str | Path | None = None,
    *,
    sync: bool = True,
    load_peers: bool = True,
    skip_peer_on_patch_version_diff: bool | None = None,
    encryption: bool | None = None,
    key_file: str | Path | None = None,
    drive_only: bool = False,
    webrtc_only: bool = False,
    webrtc_with_drive: bool = False,
    use_webrtc_turn_relay: bool = False,
) -> SyftRDSClient:
    """Log in as a DS and return a self-contained RDS client.

    Pass True to at most one transport mode. With none, the client uses
    Google Drive only. The WebRTC modes use OpenMined's Firebase project, or
    the project that ``SYFT_FIREBASE_PROJECT_ID`` and ``SYFT_FIREBASE_API_KEY``
    name. Their first login on a machine sends a sign-in link to the email.

    Args:
        drive_only: Sync over Google Drive only.
        webrtc_only: Sync over WebRTC and Firebase, with no Google Drive.
            Datasets do not work in this mode yet.
        webrtc_with_drive: Send messages over WebRTC and Firebase, and
            keep the stores and the datasets on Google Drive.
        use_webrtc_turn_relay: In the WebRTC modes, connect through the TURN
            relay of the Firebase project when no direct path works. Off by
            default, so that no client uses the relay by accident. Of two
            peers, the one whose email sorts first starts the connection, and
            only its flag counts. So both peers should pass True.
    """
    return _login(
        email=email,
        token_path=token_path,
        sync=sync,
        load_peers=load_peers,
        skip_peer_on_patch_version_diff=skip_peer_on_patch_version_diff,
        encryption=encryption,
        key_file=key_file,
        drive_only=drive_only,
        webrtc_only=webrtc_only,
        webrtc_with_drive=webrtc_with_drive,
        use_webrtc_turn_relay=use_webrtc_turn_relay,
        has_do_role=False,
        has_ds_role=True,
    )

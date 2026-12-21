from pathlib import Path

from syft.sync.client_setup import prepare_client
from syft.sync.connections.drive.drive_connections import drive_cached_client_of
from syft.sync.connections.drive.drive_owner_store import DriveOwnerStoreConnection
from syft.sync.connections.drive.drive_peering import DrivePeeringConnection
from syft.sync.connections.drive.grdrive_config import GdriveConnectionConfig
from syft.sync.connections.webrtc.firebase.auth import (
    firebase_session_path,
    session_is_refused,
    sign_in_with_emailed_link,
)
from syft.sync.connections.webrtc.firebase.project import FirebaseProject
from syft.sync.connections.webrtc.webrtc_config import WebRTCConfig
from syft.sync.environments.environment import Environment
from syft.sync.login_utils import handle_potential_version_mismatches_on_login
from syft.sync.peers.peer_store import datasite_crypto_keys_path, import_key_file
from syft.sync.syftbox_manager import SyftboxManager, SyftboxManagerConfig
from syft.sync.utils.print_utils import (
    print_client_connected,
    print_client_connecting,
)
from syft.sync.utils.syftbox_utils import check_env, get_email_colab, lowercase_email


def _verify_token_matches_email(client: SyftboxManager) -> None:
    """Raise if the account of a login of ``client`` is not the email that
    login was called with."""
    for actual in _fetch_login_emails(client):
        if lowercase_email(actual) != client.email:
            raise ValueError(
                f"Token/email mismatch: login was called with email={client.email!r} "
                f"but the provided token authenticates as {actual!r}. "
                f"Check that the token file matches the email."
            )


def _fetch_login_emails(client: SyftboxManager) -> list[str]:
    """Return the account of each login of ``client``: the peering login, and
    the Google Drive login of the stores when the peering goes through
    Firebase."""
    connections = client._connection_router.connections
    accounts = [client._connection_router.get_authenticated_email()]
    stores_on_drive = isinstance(connections.owner_store_con, DriveOwnerStoreConnection)
    peering_on_drive = isinstance(connections.peering_con, DrivePeeringConnection)
    if stores_on_drive and not peering_on_drive:
        accounts.append(drive_cached_client_of(connections).authenticated_email())
    return accounts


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
    _verify_token_matches_email(client)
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


def _maybe_check_drive_versions(config: SyftboxManagerConfig) -> bool:
    """Run the version check of a login whose peering goes over Google Drive,
    where the version file is. Call it before the client is built.

    Returns:
        Whether a version mismatch kept the data, so the state needs a repair.
        False when the peering goes through Firebase, as in ``webrtc_only``
        and ``webrtc_with_drive``: those modes have no version check.
    """
    peering_config = config.connection_router_config.peering_con
    if not isinstance(peering_config, GdriveConnectionConfig):
        return False
    return handle_potential_version_mismatches_on_login(
        config.email, peering_config.token_path
    )


def _maybe_sign_in_to_firebase(config: SyftboxManagerConfig) -> None:
    """Sign in with an emailed link to the Firebase project of a login whose
    peering goes through Firebase, if this machine has no session for it, or
    Firebase refuses the saved one."""
    peering_config = config.connection_router_config.peering_con
    if not isinstance(peering_config, WebRTCConfig):
        return
    project = FirebaseProject.from_config(peering_config)
    session_path = firebase_session_path(config.syftbox_folder, project.project_id)
    if session_path.exists() and session_is_refused(project, session_path):
        session_path.unlink()
    if not session_path.exists():
        sign_in_with_emailed_link(
            project, config.email, session_path, lambda: _ask_sign_in_link(config.email)
        )


def _maybe_fetch_colab_email(email: str | None, webrtc_only: bool) -> str | None:
    """Return ``email``. On Colab with no ``email``, return the email of the
    Google account of the notebook instead. That lookup signs in to Google, so
    a webrtc_only login, which uses no Google account, skips it."""
    email_missing_on_colab = email is None and check_env() == Environment.COLAB
    if email_missing_on_colab and not webrtc_only:
        return get_email_colab()
    return email


def _ask_sign_in_link(email: str) -> str:
    return input(f"We sent a sign-in link to {email}. Paste the link here: ")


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


def login(
    email: str | None = None,
    sync: bool = True,
    load_peers: bool = True,
    token_path: str | Path | None = None,
    skip_peer_on_patch_version_diff: bool
    | None = None,  # None: value is determined by the role
    encryption: bool | None = None,  # True: required; None: the datasite's policy
    key_file: str | Path | None = None,  # crypto_keys.json of an earlier session
    drive_only: bool = False,
    webrtc_only: bool = False,
    webrtc_with_drive: bool = False,
    use_webrtc_turn_relay: bool = False,
):
    """Log in as a DS, and return the client: the same as ``login_ds()``."""
    return login_ds(
        email,
        sync,
        load_peers,
        token_path,
        skip_peer_on_patch_version_diff=skip_peer_on_patch_version_diff,
        encryption=encryption,
        key_file=key_file,
        drive_only=drive_only,
        webrtc_only=webrtc_only,
        webrtc_with_drive=webrtc_with_drive,
        use_webrtc_turn_relay=use_webrtc_turn_relay,
    )


def login_ds(
    email: str | None = None,
    sync: bool = True,
    load_peers: bool = True,
    token_path: str | Path | None = None,
    skip_peer_on_patch_version_diff: bool
    | None = None,  # None: value is determined by the role
    encryption: bool | None = None,  # True: required; None: the datasite's policy
    key_file: str | Path | None = None,  # crypto_keys.json of an earlier session
    drive_only: bool = False,
    webrtc_only: bool = False,
    webrtc_with_drive: bool = False,
    use_webrtc_turn_relay: bool = False,
):
    """Log in as a DS, and return the client.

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
    setup = prepare_client(
        email=_maybe_fetch_colab_email(email, webrtc_only),
        token_path=token_path,
        has_ds_role=True,
        skip_peer_on_patch_version_diff=skip_peer_on_patch_version_diff,
        encryption=encryption,
        key_file=key_file,
        drive_only=drive_only,
        webrtc_only=webrtc_only,
        webrtc_with_drive=webrtc_with_drive,
        use_webrtc_turn_relay=use_webrtc_turn_relay,
        sync=sync,
        load_peers=load_peers,
    )
    config = setup.manager_config
    repair_pending = _maybe_check_drive_versions(config)
    _import_key_file(setup.key_file, config.syftbox_folder, config.email)
    _maybe_sign_in_to_firebase(config)
    client = SyftboxManager.from_config(config)
    return _init_client_login(client, setup.sync, setup.load_peers, repair_pending)


def login_do(
    email: str | None = None,
    sync: bool = True,
    load_peers: bool = True,
    token_path: str | Path | None = None,
    skip_peer_on_patch_version_diff: bool
    | None = None,  # None: value is determined by the role
    encryption: bool | None = None,  # True: required; None: the datasite's policy
    key_file: str | Path | None = None,  # crypto_keys.json of an earlier session
    drive_only: bool = False,
    webrtc_only: bool = False,
    webrtc_with_drive: bool = False,
    use_webrtc_turn_relay: bool = False,
):
    """Log in as a DO, and return the client.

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
    setup = prepare_client(
        email=_maybe_fetch_colab_email(email, webrtc_only),
        token_path=token_path,
        has_do_role=True,
        skip_peer_on_patch_version_diff=skip_peer_on_patch_version_diff,
        encryption=encryption,
        key_file=key_file,
        drive_only=drive_only,
        webrtc_only=webrtc_only,
        webrtc_with_drive=webrtc_with_drive,
        use_webrtc_turn_relay=use_webrtc_turn_relay,
        sync=sync,
        load_peers=load_peers,
    )
    config = setup.manager_config
    repair_pending = _maybe_check_drive_versions(config)
    _import_key_file(setup.key_file, config.syftbox_folder, config.email)
    _maybe_sign_in_to_firebase(config)
    client = SyftboxManager.from_config(config)
    return _init_client_login(client, setup.sync, setup.load_peers, repair_pending)

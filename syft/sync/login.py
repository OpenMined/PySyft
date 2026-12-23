from pathlib import Path

from syft.sync.login_flow import prepare_login_config, build_and_start_client
from syft.sync.environments.environment import Environment
from syft.sync.utils.syftbox_utils import check_env, get_email_colab


def _maybe_fetch_colab_email(email: str | None, webrtc_only: bool) -> str | None:
    """Return ``email``. On Colab with no ``email``, return the email of the
    Google account of the notebook instead. That lookup signs in to Google, so
    a webrtc_only login, which uses no Google account, skips it."""
    email_missing_on_colab = email is None and check_env() == Environment.COLAB
    if email_missing_on_colab and not webrtc_only:
        return get_email_colab()
    return email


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
    login_config = prepare_login_config(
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
    # The client of syft is its sync engine.
    return build_and_start_client(
        login_config, wrap_engine=lambda sync_engine: sync_engine
    )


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
    login_config = prepare_login_config(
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
    # The client of syft is its sync engine.
    return build_and_start_client(
        login_config, wrap_engine=lambda sync_engine: sync_engine
    )

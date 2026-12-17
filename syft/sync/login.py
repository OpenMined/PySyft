from dataclasses import dataclass
from pathlib import Path

from syft.sync.config.config import settings
from syft.sync.connections.webrtc.firebase.auth import (
    CONSENT_REDIRECT_URI,
    GoogleConsentRequest,
    create_google_consent_request,
    has_valid_session_and_key_bundle_proof,
    key_bundle_proof_path,
    save_key_bundle_proof,
    sign_in_with_google,
)
from syft.sync.connections.webrtc.firebase.key_bundle_proof import (
    KeyBundleProof,
    create_own_project_verifier,
)
from syft.sync.connections.webrtc.firebase.project import FirebaseProject
from syft.sync.connections.webrtc.webrtc_config import WebRTCConfig
from syft.sync.environments.environment import Environment
from syft.sync.login_utils import handle_potential_version_mismatches_on_login
from syft.sync.peers.exceptions import UnprovenKeyBundleError
from syft.sync.peers.peer_store import (
    PeerStore,
    datasite_crypto_keys_path,
    import_key_file,
)
from syft.sync.syftbox_manager import SyftboxManager, SyftboxManagerConfig
from syft.sync.utils.print_utils import (
    print_client_connected,
    print_client_connecting,
)
from syft.sync.utils.syftbox_utils import check_env, get_email_colab


def _verify_token_matches_email(client: SyftboxManager) -> None:
    """Raise if the email login was called with doesn't match the token's account."""
    actual = client._connection_router.get_authenticated_email()
    if actual.lower() != client.email.lower():
        raise ValueError(
            f"Token/email mismatch: login was called with email={client.email!r} "
            f"but the provided token authenticates as {actual!r}. "
            f"Check that the token file matches the email."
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

    A peer whose key bundle is not proven to be its own gets a printed warning,
    and the login returns the client all the same.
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

    try:
        if sync:
            client.sync()
        if load_peers:
            client.load_peers()
    except UnprovenKeyBundleError as err:
        # One peer's key record does not keep the user out of the client.
        print(f"Warning: {err}\n")
    print_client_connected(client)
    return client


def _resolve_login_params(
    email: str | None, token_path: str | Path | None
) -> tuple[str, str | Path | None]:
    """Resolve email and token_path based on environment."""
    env = check_env()

    if env == Environment.COLAB:
        if email is None:
            email = get_email_colab()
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

    return email, token_path


@dataclass(frozen=True)
class LoginTarget:
    email: str
    # None on Colab, and in WebRTC mode.
    token_path: str | Path | None
    # True when a version mismatch kept the data, and the state needs a repair.
    repair_pending: bool
    # None: the client syncs over Google Drive.
    webrtc: WebRTCConfig | None


def _resolve_login_target(
    email: str | None, token_path: str | Path | None, webrtc: bool | WebRTCConfig
) -> LoginTarget:
    """Resolve what a login connects to.

    Raises:
        ValueError: ``webrtc`` is set and ``email`` is None or ``token_path``
            is set, or ``webrtc`` is True and a Firebase setting is missing.
    """
    if webrtc is False:
        email, token_path = _resolve_login_params(email, token_path)
        repair_pending = handle_potential_version_mismatches_on_login(email, token_path)
        return LoginTarget(email, token_path, repair_pending, None)
    if email is None:
        raise ValueError("Pass your email to log in with webrtc.")
    if token_path is not None:
        raise ValueError(f"A WebRTC login takes no token_path, got {token_path!r}")
    webrtc_config = _webrtc_config_from_settings() if webrtc is True else webrtc
    return LoginTarget(email, None, False, webrtc_config)


def _webrtc_config_from_settings() -> WebRTCConfig:
    """Return the Firebase project in the settings.

    Raises:
        ValueError: A Firebase setting is missing.
    """
    if settings.firebase_project_id is None:
        raise ValueError(
            "Set SYFT_FIREBASE_PROJECT_ID to the Firebase project for WebRTC, then "
            "log in again."
        )
    if settings.firebase_api_key is None:
        raise ValueError(
            "Set SYFT_FIREBASE_API_KEY to the web API key of the Firebase project, "
            "then log in again."
        )
    return WebRTCConfig(
        firebase_project_id=settings.firebase_project_id,
        firebase_api_key=settings.firebase_api_key,
    )


def _maybe_sign_in_to_firebase(target: LoginTarget, syftbox_folder: Path) -> None:
    """Sign in to the Firebase project of a WebRTC login with Google, unless
    this machine has a sign-in that still works.

    The Google ID token of the sign-in proves the key bundle of the user, so the
    key file is loaded, or created, first.
    """
    if target.webrtc is None:
        return
    project = FirebaseProject.from_config(target.webrtc)
    keys_path = datasite_crypto_keys_path(syftbox_folder, target.email)
    peer_store = PeerStore.create(target.email, keys_path)
    bundle = peer_store.get_public_bundle()
    if not has_valid_session_and_key_bundle_proof(
        project, target.email, bundle, syftbox_folder
    ):
        _sign_in_and_save_key_bundle_proof(project, peer_store, syftbox_folder)


def _sign_in_and_save_key_bundle_proof(
    project: FirebaseProject, peer_store: PeerStore, syftbox_folder: Path
) -> None:
    """Sign in to ``project`` with Google, and save the session and the proof of
    the key bundle of ``peer_store``.

    Raises:
        ValueError: The user signed in with the Google account of another
            email.
        KeyBundleProofError: The pk_token does not prove the bundle.
        ConnectionError: Firebase refuses the sign-in.
    """
    bundle = peer_store.get_public_bundle()
    consent_request = create_google_consent_request(project, peer_store.email, bundle)
    redirect_url = _ask_google_consent(consent_request)
    pk_token = sign_in_with_google(
        project, syftbox_folder, consent_request, redirect_url
    )
    signature = peer_store.sign_with_identity_key(pk_token.encode())
    proof = KeyBundleProof.from_signature(
        bundle, pk_token, consent_request.nonce_rnd, signature
    )
    # A proof that fails here would fail at each peer.
    create_own_project_verifier(proof).verify(peer_store.email, proof.to_record())
    proof_path = key_bundle_proof_path(syftbox_folder, project.project_id)
    save_key_bundle_proof(proof_path, proof)


def _ask_google_consent(consent_request: GoogleConsentRequest) -> str:
    """Ask the user to consent on the Google page of ``consent_request``, and
    return the address that Google then sends the browser to."""
    print(
        f"Sign in with the Google account of {consent_request.email}:\n\n"
        f"  {consent_request.url}\n\n"
        f"Google then sends the browser to a page at {CONSENT_REDIRECT_URI} that "
        "does not load."
    )
    return input("Paste the address of that page here: ").strip()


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
    webrtc: bool | WebRTCConfig = False,  # True: the Firebase project in the settings
):
    return login_ds(
        email,
        sync,
        load_peers,
        token_path,
        skip_peer_on_patch_version_diff=skip_peer_on_patch_version_diff,
        encryption=encryption,
        key_file=key_file,
        webrtc=webrtc,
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
    webrtc: bool | WebRTCConfig = False,  # True: the Firebase project in the settings
):
    target = _resolve_login_target(email, token_path, webrtc)
    config = _manager_config(
        target,
        has_ds_role=True,
        skip_peer_on_patch_version_diff=skip_peer_on_patch_version_diff,
        encryption=encryption,
    )
    _import_key_file(key_file, config.syftbox_folder, target.email)
    _maybe_sign_in_to_firebase(target, config.syftbox_folder)
    client = SyftboxManager.from_config(config)

    return _init_client_login(client, sync, load_peers, target.repair_pending)


def login_do(
    email: str | None = None,
    sync: bool = True,
    load_peers: bool = True,
    token_path: str | Path | None = None,
    skip_peer_on_patch_version_diff: bool
    | None = None,  # None: value is determined by the role
    encryption: bool | None = None,  # True: required; None: the datasite's policy
    key_file: str | Path | None = None,  # crypto_keys.json of an earlier session
    webrtc: bool | WebRTCConfig = False,  # True: the Firebase project in the settings
):
    target = _resolve_login_target(email, token_path, webrtc)
    config = _manager_config(
        target,
        has_do_role=True,
        skip_peer_on_patch_version_diff=skip_peer_on_patch_version_diff,
        encryption=encryption,
    )
    _import_key_file(key_file, config.syftbox_folder, target.email)
    _maybe_sign_in_to_firebase(target, config.syftbox_folder)
    client = SyftboxManager.from_config(config)

    return _init_client_login(client, sync, load_peers, target.repair_pending)


def _manager_config(target: LoginTarget, **config_kwargs) -> SyftboxManagerConfig:
    """The config of a manager that logs in to ``target``, on Colab or in
    Jupyter."""
    if check_env() == Environment.COLAB:
        return SyftboxManagerConfig.for_colab(
            email=target.email, webrtc=target.webrtc, **config_kwargs
        )
    token_path = Path(target.token_path) if target.token_path is not None else None
    return SyftboxManagerConfig.for_jupyter(
        email=target.email, token_path=token_path, webrtc=target.webrtc, **config_kwargs
    )

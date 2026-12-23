"""Login helpers for enclave-flow participants."""

from pathlib import Path

from syft_rds.config import DATASET_COLLECTION_SPECS

from syft.sync.login_flow import prepare_login_config, build_and_start_client
from syft.sync.login import _maybe_fetch_colab_email
from syft_enclaves.client import SyftEnclaveClient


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
) -> SyftEnclaveClient:
    """The login of ``login_do()`` and ``login_ds()``, with the roles of the
    client. An enclave participant logs in over Google Drive only.

    Keys are persisted per-datasite to
    ``<syftbox_folder>/<email>/private/crypto_keys.json`` (a stable identity
    across sessions; never synced to Drive). The client makes them at the
    first login. ``key_file`` restores the keys of an earlier session: it is
    copied to that path before the client is built.
    """
    login_config = prepare_login_config(
        email=_maybe_fetch_colab_email(email, webrtc_only=False),
        token_path=token_path,
        has_do_role=has_do_role,
        has_ds_role=has_ds_role,
        skip_peer_on_patch_version_diff=skip_peer_on_patch_version_diff,
        encryption=encryption,
        key_file=key_file,
        sync=sync,
        load_peers=load_peers,
        collection_specs=DATASET_COLLECTION_SPECS,
    )
    return build_and_start_client(
        login_config, wrap_engine=SyftEnclaveClient.from_sync_engine
    )


def login_do(
    email: str | None = None,
    token_path: str | Path | None = None,
    sync: bool = True,
    load_peers: bool = True,
    skip_peer_on_patch_version_diff: bool | None = None,
    encryption: bool | None = None,
    key_file: str | Path | None = None,
) -> SyftEnclaveClient:
    """Log in a data owner for an enclave computation.

    Set ``encryption=True`` to require encryption with every peer, and
    ``False`` to encrypt only with each peer that requires it, such as an
    enclave. Without it, the client takes the policy of its SyftBox, or
    ``False`` on a new one.

    ``key_file`` is the ``crypto_keys.json`` of an earlier session, e.g. an
    uploaded file on Colab. Without it, the first login makes new keys.
    """
    return _login(
        email=email,
        token_path=token_path,
        sync=sync,
        load_peers=load_peers,
        skip_peer_on_patch_version_diff=skip_peer_on_patch_version_diff,
        has_do_role=True,
        has_ds_role=True,
        encryption=encryption,
        key_file=key_file,
    )


def login_ds(
    email: str | None = None,
    token_path: str | Path | None = None,
    sync: bool = True,
    load_peers: bool = True,
    skip_peer_on_patch_version_diff: bool | None = None,
    encryption: bool | None = None,
    key_file: str | Path | None = None,
) -> SyftEnclaveClient:
    """Log in a data scientist for an enclave computation.

    Set ``encryption=True`` to require encryption with every peer, and
    ``False`` to encrypt only with each peer that requires it, such as an
    enclave. Without it, the client takes the policy of its SyftBox, or
    ``False`` on a new one.

    ``key_file`` is the ``crypto_keys.json`` of an earlier session, e.g. an
    uploaded file on Colab. Without it, the first login makes new keys.
    """
    return _login(
        email=email,
        token_path=token_path,
        sync=sync,
        load_peers=load_peers,
        skip_peer_on_patch_version_diff=skip_peer_on_patch_version_diff,
        has_do_role=False,
        has_ds_role=True,
        encryption=encryption,
        key_file=key_file,
    )

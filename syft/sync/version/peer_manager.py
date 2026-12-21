"""
PeerManager for managing peers, version information, and compatibility checks.
"""

import json
import logging
import warnings
from concurrent.futures import ThreadPoolExecutor
from enum import Enum
from pathlib import Path
from typing import Dict, List, NoReturn, Optional
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, PrivateAttr, model_validator
from syft.sync.connections.connection_router import ConnectionRouter
from syft.sync.encryption_policy import EncryptionPolicy
from syft.sync.peers.peer import Peer, PeerNotReadyError, PeerSetupError, PeerState
from syft.sync.peers.peer_store import (
    PeerStore,
    datasite_crypto_keys_path,
    datasite_settings_path,
    resolve_encryption_policy,
)
from syft.sync.connections.exceptions import ConnectionUnavailableError
from syft.sync.utils.print_utils import (
    print_peer_already_connected,
    print_peer_connection_established,
    print_peer_request_accepting,
    print_peer_request_resending,
    print_peer_request_sending,
    print_peer_request_sent,
)
from syft.sync.version.exceptions import (
    UnreadablePeerInfoError,
    VersionMismatchError,
    VersionUnknownError,
    peer_info_unavailable_reason,
    unsupported_peer_reason,
)
from syft.sync.version.peer_info import PeerInfo
from syft.sync.version.version_info import CompatibilityStatus, VersionInfo

logger = logging.getLogger(__name__)


class CompatAction(str, Enum):
    """What the caller is doing — used to phrase warning messages."""

    SYNC = "sync"
    SUBMIT = "submit"
    EXECUTE = "execute"


class PeerCompatibilityResult(BaseModel):
    """Outcome of a per-peer version compatibility check.

    Carries enough context for callers to either warn (`maybe_warn`) or raise
    (`raise_on_skip`) without re-deriving anything from PeerManager state.
    """

    peer_email: str
    status: CompatibilityStatus
    should_skip: bool
    action: Optional[CompatAction] = None
    explanation_skip: Optional[str] = None
    explanation_not_skip: Optional[str] = None
    suppress_version_warnings: bool = False
    local_version: Optional[VersionInfo] = None
    peer_version: Optional[VersionInfo] = None
    # Why an UNKNOWN peer is unknown, when that is more than "not shared yet".
    unknown_reason: Optional[str] = None

    # TODO: rename `maybe_warn` -> `maybe_log` and `suppress_version_warnings`
    # -> `suppress_version_logs`. The body now emits via logger.info() rather
    # than warnings.warn(), so the "warn" naming is misleading. Held off on
    # the rename to keep this change minimal; do it in a follow-up that
    # updates the public API and all call sites.
    def maybe_warn(self) -> None:
        """Emit an INFO log, picking explanation_skip vs explanation_not_skip.

        Appends an override hint only when skipping. Respects
        suppress_version_warnings.
        """
        if self.suppress_version_warnings:
            return
        elif self.should_skip:
            if self.explanation_skip:
                logger.info(
                    f"{self.explanation_skip} Use ignore_peer_version=True to override."
                )
        elif self.explanation_not_skip:
            logger.info(self.explanation_not_skip)

    def raise_on_skip(self, operation: str) -> None:
        """Raise the appropriate VersionError if `should_skip` is True."""
        if not self.should_skip:
            return
        elif self.status == CompatibilityStatus.UNKNOWN:
            raise VersionUnknownError(
                self.peer_email, operation, reason=self.unknown_reason
            )
        else:
            reason = self.explanation_skip or "version mismatch"
            raise VersionMismatchError(
                self.peer_email, self.local_version, self.peer_version, reason
            )


class PeerManagerConfig(BaseModel):
    """Configuration for PeerManager."""

    model_config = ConfigDict(extra="forbid")

    syftbox_folder: Path
    email: str = ""
    # Proceeds with a peer whose version is unknown or whose client version is
    # incompatible, instead of skipping it.
    force_ignore_peer_version: bool = False
    suppress_version_warnings: bool = False
    n_threads: int = 10
    has_do_role: bool = False
    has_ds_role: bool = False
    # None: the policy of the datasite on disk, or OPTIONAL on a new datasite.
    encryption_policy: Optional[EncryptionPolicy] = None
    skip_peer_on_patch_version_diff: Optional[bool] = (
        None  # None: value is determined by the role (resolves to has_do_role)
    )

    @property
    def crypto_keys_path(self) -> Path:
        """Per-datasite encryption key file for this participant
        (``<syftbox_folder>/<email>/private/crypto_keys.json``)."""
        return datasite_crypto_keys_path(self.syftbox_folder, self.email)

    @property
    def settings_path(self) -> Path:
        """Per-datasite settings file, shared by every process on the datasite."""
        return datasite_settings_path(self.syftbox_folder, self.email)

    @model_validator(mode="after")
    def _default_skip_peer_on_patch(self) -> "PeerManagerConfig":
        if self.skip_peer_on_patch_version_diff is None:
            self.skip_peer_on_patch_version_diff = self.has_do_role
        return self


class PeerManager(BaseModel):
    """Manages version information for self and peers."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    syftbox_folder: Path
    connection_router: ConnectionRouter
    peer_store: PeerStore
    force_ignore_peer_version: bool = False
    suppress_version_warnings: bool = False
    n_threads: int = 10
    has_do_role: bool = False
    has_ds_role: bool = False
    skip_peer_on_patch_version_diff: bool = False
    # Whether load_peers() finds the peers that deleted their SyftBox, for the
    # caller to remove. The enclave mode turns it off: an enclave starts a new
    # SyftBox at each boot.
    auto_remove_peers: bool = True

    _own_version: Optional[VersionInfo] = PrivateAttr(default=None)
    # The id of this SyftBox, from its published version file. None until the
    # first peer info this client builds.
    _own_syftbox_id: Optional[str] = PrivateAttr(default=None)
    _executor: Optional[ThreadPoolExecutor] = PrivateAttr(default=None)
    # Set by the first load_peers(), which records Peer.state_at_start.
    _first_load_done: bool = PrivateAttr(default=False)
    # peer email -> why its info file could not be read. Such a peer runs a
    # syft release this one does not support, and is refused with that reason.
    _unreadable_peer_info: Dict[str, str] = PrivateAttr(default_factory=dict)

    # ========== Peer List Properties ==========

    def clear_caches(self) -> None:
        """Clear the caches.

        After ``delete_syftbox`` this also gives the next SyftBox a new id.
        """
        self.peer_store.clear_caches()
        self._own_syftbox_id = None

    @property
    def approved_peers(self) -> List[Peer]:
        """Get all approved peers (DO side)."""
        return self.peer_store.approved_peers

    @property
    def requested_by_peer_peers(self) -> List[Peer]:
        """Get all peers that requested us (DO side)."""
        return self.peer_store.requested_by_peer_peers

    @property
    def requested_by_me_peers(self) -> List[Peer]:
        """Get all peers we requested but haven't reciprocated yet."""
        return self.peer_store.requested_by_me_peers

    @property
    def syncable_peers(self) -> List[Peer]:
        """Get all peers we can sync with (DS side)."""
        return self.peer_store.syncable_peers

    @staticmethod
    def peer_store_from_config(config: PeerManagerConfig, email: str = "") -> PeerStore:
        """The peer store ``config`` describes. The manager builds it before the
        connection router, which holds it for every part.

        ``email`` is a fallback for configs built without one; the config's own
        ``email`` takes precedence so the key path matches the datasite.
        """
        return PeerStore.create(
            email=config.email or email,
            encryption_policy=resolve_encryption_policy(
                config.settings_path, config.encryption_policy
            ),
            keys_path=config.crypto_keys_path,
        )

    @classmethod
    def from_config(
        cls, config: PeerManagerConfig, connection_router: ConnectionRouter
    ) -> "PeerManager":
        """``config`` holds plain values only. ``connection_router`` is live and
        shared with the other parts of the manager, so the caller builds it
        once and passes it in next to the config (see
        ``SyftboxManager.from_config``). The peer store is the router's."""
        return cls(
            syftbox_folder=config.syftbox_folder,
            connection_router=connection_router,
            peer_store=connection_router.peer_store,
            force_ignore_peer_version=config.force_ignore_peer_version,
            suppress_version_warnings=config.suppress_version_warnings,
            n_threads=config.n_threads,
            has_do_role=config.has_do_role,
            has_ds_role=config.has_ds_role,
            skip_peer_on_patch_version_diff=bool(
                config.skip_peer_on_patch_version_diff
            ),
        )

    def model_post_init(self, __context) -> None:
        """Initialize the thread pool executor."""
        self._executor = ThreadPoolExecutor(max_workers=self.n_threads)

    def get_own_version(self) -> VersionInfo:
        """Get current client's version info."""
        if self._own_version is None:
            self._own_version = VersionInfo.current()
        return self._own_version

    def get_own_peer_info(self) -> PeerInfo:
        """What this client publishes to its peers."""
        return PeerInfo(
            version_info=self.get_own_version(),
            encryption_policy=self.peer_store.encryption_policy,
            syftbox_id=self._get_own_syftbox_id(),
        )

    def _get_own_syftbox_id(self) -> str:
        """The id of this SyftBox: the one in its published version file, or a
        new one when that file has none, because the SyftBox is new or an
        earlier release wrote the file.

        Raises:
            ConnectionUnavailableError: when Drive cannot be reached.
            UnreadablePeerInfoError: when an unsupported release wrote the file.
        """
        if self._own_syftbox_id is None:
            published_info = self.connection_router.read_own_peer_info_file()
            published_id = (
                published_info.syftbox_id if published_info is not None else None
            )
            self._own_syftbox_id = published_id or uuid4().hex
        return self._own_syftbox_id

    def write_own_peer_info(self) -> None:
        """Write the peer info file to own SyftBox folder, and the version to local disk."""
        from syft.sync.version.local_version import write_local_version

        self.connection_router.write_peer_info_file(self.get_own_peer_info())
        write_local_version(self.syftbox_folder)

    def share_peer_info_with_peer(self, peer_email: str) -> None:
        """Share the peer info file with a peer so they can read it."""
        self.connection_router.share_peer_info_file_with_peer(
            peer_email, self.get_own_peer_info()
        )

    def get_cached_peer(self, email: str) -> Optional[Peer]:
        """Get a peer by email, or None if not found."""
        return self.peer_store.get_cached_peer(email)

    def load_peer_info(self, peer_email: str) -> Optional[PeerInfo]:
        """Load the info of a single peer (blocking).

        Returns None when the peer has no file, or one this release cannot read.
        """
        peer_info = self._read_peer_info_or_none(
            peer_email, self.connection_router.read_peer_info_file
        )
        self._set_peer_info(peer_email, peer_info)
        return peer_info

    def _read_peer_info_or_none(self, peer_email: str, read) -> Optional[PeerInfo]:
        """``read(peer_email)``, or None when the file cannot be read.

        An unreadable file means the peer runs a syft release this one does
        not support; the reason is kept so the peer is refused with it.

        Raises:
            ConnectionUnavailableError: when the backend cannot be reached.
        """
        try:
            peer_info = read(peer_email)
        except UnreadablePeerInfoError as e:
            self._unreadable_peer_info[peer_email] = str(e)
            if not self.suppress_version_warnings:
                warnings.warn(unsupported_peer_reason(peer_email, str(e)))
            return None
        self._unreadable_peer_info.pop(peer_email, None)
        return peer_info

    def _set_peer_info(self, peer_email: str, peer_info: Optional[PeerInfo]) -> None:
        """Cache a freshly loaded peer info on the peer.

        A read that finds nothing keeps the info known before: a peer that
        deleted its SyftBox still sends messages under its last policy, such
        as the deletes of its files. A file this release cannot read drops it:
        the peer now runs a release this one does not support.
        """
        cached_peer = self.get_cached_peer(peer_email)
        if cached_peer is None:
            return
        if peer_info is not None:
            cached_peer.info = peer_info
        elif peer_email in self._unreadable_peer_info:
            cached_peer.info = None

    def _load_single_peer_info(self, peer_email: str) -> tuple[str, Optional[PeerInfo]]:
        """Load the info of a single peer. Used by parallel loader.

        A peer whose file cannot be read gets None, so it does not stop the sync.

        Raises:
            ConnectionUnavailableError: when the backend cannot be reached.
        """
        # A copy per thread: the connection may not be thread-safe
        peering = self.connection_router.connections.peering_con.clone_for_thread()
        try:
            return (
                peer_email,
                self._read_peer_info_or_none(peer_email, peering.read_peer_info),
            )
        except ConnectionUnavailableError:
            raise
        except Exception as e:
            if not self.suppress_version_warnings:
                warnings.warn(f"Failed to load peer info for {peer_email}: {e}")
            return (peer_email, None)

    def load_peer_infos_parallel(
        self, peer_emails: List[str], force: bool = False
    ) -> Dict[str, Optional[PeerInfo]]:
        """Load the infos of multiple peers in parallel using internal executor."""

        if not peer_emails:
            return {}

        # Submit all tasks and collect results
        results = list(self._executor.map(self._load_single_peer_info, peer_emails))

        for email, peer_info in results:
            self._set_peer_info(email, peer_info)

        return dict(results)

    def get_peer_version(self, peer_email: str) -> Optional[VersionInfo]:
        """Get cached version for peer, None if not loaded or not available."""
        peer = self.get_cached_peer(peer_email)
        return peer.version if peer else None

    def clear_peer_info(self, peer_email: str) -> None:
        """Clear the cached info of a peer (useful for testing)."""
        cached_peer = self.get_cached_peer(peer_email)
        if cached_peer:
            cached_peer.info = None

    def peer_compatibility_status(self, peer_email: str) -> CompatibilityStatus:
        """Get the CompatibilityStatus for a peer (UNKNOWN if version not loaded)."""
        peer_version = self.get_peer_version(peer_email)
        return self.get_own_version().compatibility_status_with(peer_version)

    def is_peer_version_compatible(self, peer_email: str) -> bool:
        """True for SAME and PATCH_DIFF; False for INCOMPATIBLE and UNKNOWN."""
        status = self.peer_compatibility_status(peer_email)
        return status in (CompatibilityStatus.SAME, CompatibilityStatus.PATCH_DIFF)

    def get_peer_compatibility_status(
        self,
        peer_email: str,
        action: CompatAction,
        ignore_peer_version: bool = False,
    ) -> PeerCompatibilityResult:
        """Build a PeerCompatibilityResult describing whether the caller should
        skip / raise / warn for this peer.

        SAME → no skip, no log.

        PATCH_DIFF → no skip and a "patch differs" log, or a skip when
        `skip_peer_on_patch_version_diff` is set.

        INCOMPATIBLE and UNKNOWN → skip, unless effective
        `force_ignore_peer_version or ignore_peer_version`. The UNKNOWN message
        includes a "call client.sync()" hint. A protocol applies its own floor on
        top of this gate, so a peer that passes here can still be refused for one
        protocol and accepted for another.
        """
        own_version = self.get_own_version()
        peer_version = self.get_peer_version(peer_email)
        status = self.peer_compatibility_status(peer_email)
        common = dict(
            peer_email=peer_email,
            status=status,
            action=action,
            suppress_version_warnings=self.suppress_version_warnings,
            local_version=own_version,
            peer_version=peer_version,
        )

        if status == CompatibilityStatus.SAME:
            return PeerCompatibilityResult(should_skip=False, **common)

        if status == CompatibilityStatus.PATCH_DIFF:
            patch_text = (
                own_version.get_patch_warning_text(peer_version)
                if peer_version is not None
                else None
            )
            if self.skip_peer_on_patch_version_diff:
                effective_ignore = self.force_ignore_peer_version or ignore_peer_version
                if effective_ignore:
                    return PeerCompatibilityResult(
                        should_skip=False,
                        explanation_not_skip=(
                            f"Proceeding anyway to {action.value} for peer "
                            f"{peer_email}: {patch_text}."
                        ),
                        **common,
                    )
                return PeerCompatibilityResult(
                    should_skip=True,
                    explanation_skip=f"Skipping peer {peer_email}: {patch_text}.",
                    **common,
                )
            explanation_not_skip = (
                f"Peer {peer_email}: {patch_text}" if patch_text else None
            )
            return PeerCompatibilityResult(
                should_skip=False,
                explanation_not_skip=explanation_not_skip,
                **common,
            )

        # UNKNOWN or INCOMPATIBLE. An unknown peer has no capabilities to check,
        # and an incompatible client version is refused by default. Either way the
        # override lets the caller proceed.
        if status == CompatibilityStatus.UNKNOWN:
            unreadable = self._unreadable_peer_info.get(peer_email)
            if unreadable is not None:
                detail = unsupported_peer_reason(peer_email, unreadable)
                common["unknown_reason"] = detail
            else:
                detail = peer_info_unavailable_reason(peer_email)
        else:
            detail = own_version.get_incompatibility_reason(peer_version)

        effective_ignore = self.force_ignore_peer_version or ignore_peer_version
        if effective_ignore:
            return PeerCompatibilityResult(
                should_skip=False,
                explanation_not_skip=(
                    f"Proceeding anyway to {action.value} for peer "
                    f"{peer_email}: {detail}."
                ),
                **common,
            )
        return PeerCompatibilityResult(
            should_skip=True,
            explanation_skip=f"Skipping peer {peer_email}: {detail}.",
            **common,
        )

    def get_compatible_peer_emails_for_syncing(
        self,
        peer_emails: List[str],
        ignore_peer_version: bool = False,
    ) -> List[str]:
        """Filter peer emails to those compatible enough to sync with.

        Uses `get_peer_compatibility_status` and emits any associated warnings
        via `PeerCompatibilityResult.maybe_warn()`.
        """
        compatible: List[str] = []
        for email in peer_emails:
            result = self.get_peer_compatibility_status(
                email,
                action=CompatAction.SYNC,
                ignore_peer_version=ignore_peer_version,
            )
            result.maybe_warn()
            if not result.should_skip:
                compatible.append(email)
        return compatible

    def warn_if_all_peers_incompatible(self, peer_emails: List[str]) -> None:
        """Warn if all connected peers are incompatible (used by DS during sync)."""
        if self.suppress_version_warnings:
            return
        if self.force_ignore_peer_version:
            return
        if not peer_emails:
            return

        any_compatible = any(
            self.peer_compatibility_status(email)
            in (CompatibilityStatus.SAME, CompatibilityStatus.PATCH_DIFF)
            for email in peer_emails
        )
        if not any_compatible:
            warnings.warn(
                f"None of your peers ({len(peer_emails)}) can receive jobs or "
                "datasets yet. For each one, either their account info is not "
                "available yet (usually the connection request has not been "
                "approved yet, or they have not created their account yet, or "
                "recently deleted it), or they run an incompatible client version. "
                "Once that is fixed, call client.sync()."
            )

    def shutdown(self) -> None:
        """Shutdown the thread pool executor."""
        if self._executor:
            self._executor.shutdown(wait=False)

    # ========== Peer Management Methods ==========

    def add_peer(self, peer_email: str, force: bool = False, verbose: bool = True):
        """Add a peer — creates peer datasite folders on own drive, shares with peer.

        State-aware and idempotent:
        - If peer is REQUESTED_BY_PEER, creates our folders and marks ACCEPTED.
        - If peer is REQUESTED_BY_ME or ACCEPTED, skips (unless force=True).
        - If no existing peer, creates folders and marks REQUESTED_BY_ME.
        """
        existing_peer_obj = self.get_cached_peer(peer_email)
        if self._return_early(existing_peer_obj, peer_email, force, verbose):
            return

        is_accepting = (
            existing_peer_obj is not None
            and existing_peer_obj.state == PeerState.REQUESTED_BY_PEER
        )
        new_state = PeerState.ACCEPTED if is_accepting else PeerState.REQUESTED_BY_ME
        if verbose:
            self._print_add_peer_start(peer_email, force, is_accepting)

        # Both sides publish their bundle at peering, so a pair can start to
        # encrypt in a later session. The bundle and the version file go out
        # before the channels, so a peer that finds the channels can read both.
        self._write_encryption_bundle_for_peer(peer_email)
        self.share_peer_info_with_peer(peer_email)
        peer = self.connection_router.add_peer(peer_email=peer_email, verbose=False)
        self._read_info_and_bundle_of(peer)

        self.connection_router.update_peer_state(
            peer_email,
            new_state.value,
            public_encryption_bundle=peer.public_encryption_bundle,
            syftbox_id=peer.recorded_syftbox_id,
        )
        peer.state = new_state
        self.peer_store.set_peer(peer)

        if verbose:
            self._print_add_peer_done(peer_email, is_accepting)

    def _read_info_and_bundle_of(self, peer: Peer) -> None:
        """Read the version file and the key bundle that ``peer`` published, and
        record its SyftBox id.

        A peer on an unsupported release still completes peering; every version
        check then refuses it with the reason. The bundle is None until the
        peer publishes one.
        """
        peer.info = self._read_peer_info_or_none(
            peer.email, self.connection_router.read_peer_info_file
        )
        peer.public_encryption_bundle = self._read_peer_encryption_bundle(peer.email)
        peer.recorded_syftbox_id = peer.syftbox_id

    def _return_early(
        self, existing_peer_obj, peer_email: str, force: bool, verbose: bool
    ) -> bool:
        """True if the peer is already requested by us or accepted (unless force).

        REQUESTED_BY_PEER returns False so add_peer accepts the incoming request.
        """
        if not existing_peer_obj or force:
            return False
        state = existing_peer_obj.state
        if state not in (PeerState.REQUESTED_BY_ME, PeerState.ACCEPTED):
            return False
        if verbose:
            print_peer_already_connected(peer_email, state.value)
        return True

    def _print_add_peer_start(
        self, peer_email: str, force: bool, is_accepting: bool
    ) -> None:
        if force:
            print_peer_request_resending(peer_email)
        elif is_accepting:
            print_peer_request_accepting(peer_email)
        else:
            print_peer_request_sending(peer_email)

    def _print_add_peer_done(self, peer_email: str, is_accepting: bool) -> None:
        if is_accepting:
            print_peer_connection_established(peer_email)
        else:
            print_peer_request_sent(peer_email)

    def _write_encryption_bundle_for_peer(self, peer_email: str) -> dict | None:
        """Write own encryption bundle for a peer."""
        bundle = self.peer_store.get_public_bundle()
        bundle_json = json.dumps({"public_encryption_bundle": bundle})
        self.connection_router.write_encryption_bundle(peer_email, bundle_json)
        self.connection_router.share_encryption_bundles_folder(peer_email)
        return bundle

    def _read_peer_encryption_bundle(self, peer_email: str) -> dict | None:
        """The bundle ``peer_email`` published for us, or None when it has not published one.

        Raises:
            ValueError: when the published bundle file is not valid JSON.
            KeyError: when it holds no bundle.
        """
        bundle_json = self.connection_router.read_peer_encryption_bundle(peer_email)
        if not bundle_json:
            return None
        return json.loads(bundle_json)["public_encryption_bundle"]

    def load_peers(self, force_download: bool = False) -> List[str]:
        """Load peers: from JSON (accepted + requested_by_me) + new requests from folder scan.

        It first reads the changes feed, so it sees what peers shared just now.
        It also finds the peers to remove, see ``_find_peer_emails_to_remove``,
        and records the first SyftBox id seen of every other peer.

        Args:
            force_download: If True, re-fetch SYFT_peers.json from Drive instead
                of using the cached copy. Use when an external writer (e.g. another
                process) may have modified the file.

        Returns:
            The emails of the accepted peers that deleted their SyftBox. The
            caller removes them with ``remove_peer``.
        """
        if not self.has_do_role and not self.has_ds_role:
            raise ValueError("Client has no role. Set has_do_role or has_ds_role.")

        self.connection_router.update_cache_from_changes_feed()
        json_peers = self.connection_router.get_all_peers_from_json(
            force_download=force_download
        )
        emails_with_channels = self.connection_router.get_peers_with_channels_to_me()
        peers = self._peers_from_registry_and_channels(json_peers, emails_with_channels)

        first_load = not self._first_load_done
        if first_load:
            self._first_load_done = True
            for p in peers:
                if p.state in (PeerState.ACCEPTED, PeerState.REQUESTED_BY_PEER):
                    p.state_at_start = p.state
        self.peer_store.set_peers(peers)
        self.load_peer_infos_parallel([peer.email for peer in peers])
        peer_emails_to_remove = []
        if self.auto_remove_peers:
            peer_emails_to_remove = self._find_peer_emails_to_remove(
                peers, emails_with_channels
            )
        other_peers = [p for p in peers if p.email not in peer_emails_to_remove]
        self._record_first_syftbox_ids(other_peers)

        # Peer policies are known only after the versions load.
        encrypted = [
            p
            for p in peers
            if p.state in (PeerState.ACCEPTED, PeerState.REQUESTED_BY_ME)
            and self.peer_store.pair_encrypts(p)
        ]
        if first_load:
            # Only a pair that encrypts uses the bundle we published.
            self._check_published_bundles([p.email for p in encrypted])
        self._read_missing_peer_bundles(encrypted)
        return peer_emails_to_remove

    def _peers_from_registry_and_channels(
        self, json_peers: List[Peer], emails_with_channels: set[str]
    ) -> List[Peer]:
        """The accepted and requested peers of the peer list, and a request from
        every other peer that opened channels towards me.

        A peer I requested that opened channels approved me, so it is accepted
        now. A peer I rejected stays out.
        """
        peers = [
            p
            for p in json_peers
            if p.state in (PeerState.ACCEPTED, PeerState.REQUESTED_BY_ME)
        ]
        for peer in peers:
            if peer.is_requested_by_me and peer.email in emails_with_channels:
                # Both sides created folders — upgrade state
                peer.state = PeerState.ACCEPTED
                self.connection_router.update_peer_state(
                    peer.email, PeerState.ACCEPTED.value
                )

        decided_emails = {
            p.email
            for p in json_peers
            if p.state
            in (PeerState.ACCEPTED, PeerState.REQUESTED_BY_ME, PeerState.REJECTED)
        }
        for email in sorted(emails_with_channels - decided_emails):
            peers.append(
                Peer(
                    email=email,
                    platforms=[self.connection_router.connections.platform],
                    state=PeerState.REQUESTED_BY_PEER,
                )
            )
        return peers

    def _find_peer_emails_to_remove(
        self, peers: List[Peer], emails_with_channels: set[str]
    ) -> List[str]:
        """The emails of the accepted peers that deleted their SyftBox: their
        channels to me are gone, or they publish another SyftBox id."""
        peer_emails_to_remove = []
        for peer in peers:
            channels_gone = peer.email not in emails_with_channels
            if peer.is_approved and (channels_gone or peer.has_new_syftbox):
                peer_emails_to_remove.append(peer.email)
        return peer_emails_to_remove

    def remove_peer(self, peer_email: str) -> None:
        """Remove ``peer_email`` from my peers: delete my channels with it, its
        entry in SYFT_peers.json, and what this process knows of it. To
        connect again, the user adds the peer again."""
        self.connection_router.remove_peer(peer_email)
        self.peer_store.remove_peer(peer_email)

    def _record_first_syftbox_ids(self, peers: List[Peer]) -> None:
        """Record the SyftBox id of each accepted peer that has none recorded,
        such as a peer in the peer list of an earlier release."""
        for peer in peers:
            first_id_seen = (
                peer.recorded_syftbox_id is None and peer.syftbox_id is not None
            )
            if peer.is_approved and first_id_seen:
                peer.recorded_syftbox_id = peer.syftbox_id
                self.connection_router.update_peer_state(
                    peer.email,
                    peer.state.value,
                    syftbox_id=peer.syftbox_id,
                    force_download=True,
                )

    def _check_published_bundles(self, peer_emails: list[str]) -> None:
        """Raise when a bundle this client published differs from its keys.

        A runtime without the key file of the account makes new keys, and
        peers keep the bundle of the earlier keys. The keys do not change
        while the process runs, so the first peer load checks once.

        Raises:
            ValueError: when a published bundle carries other keys.
        """
        own_bundle = self.peer_store.get_public_bundle()
        published = self._executor.map(self._read_own_published_bundle, peer_emails)
        for peer_email, bundle in zip(peer_emails, published):
            if bundle is not None and bundle != own_bundle:
                raise ValueError(
                    f"The encryption key published for {peer_email} is not the "
                    "key of this client: this account already has a key. Log in "
                    "again with the key file of this account."
                )

    def _read_own_published_bundle(self, peer_email: str) -> dict | None:
        """The bundle this client published for ``peer_email``, or None (thread-safe)."""
        peering = self.connection_router.connections.peering_con.clone_for_thread()
        bundle_json = peering.read_own_key_bundle(peer_email)
        if bundle_json is None:
            return None
        return json.loads(bundle_json)["public_encryption_bundle"]

    def _read_missing_peer_bundles(self, peers: list[Peer]) -> None:
        """Read the published bundle of every peer we hold none for."""
        for peer in peers:
            if self.peer_store.has_peer_bundle(peer.email):
                continue
            bundle = self._read_peer_encryption_bundle(peer.email)
            if bundle:
                self.peer_store.set_peer_bundle(peer.email, bundle)
                self.connection_router.update_peer_state(
                    peer.email, peer.state.value, public_encryption_bundle=bundle
                )

    def check_encryption_policy(self) -> None:
        """Raise when the datasite policy on disk is not the policy of this client.

        Another process may have deleted the SyftBox and started with another
        policy. A missing settings file gets the policy of this client.

        Raises:
            EncryptionPolicyMismatchError: if the policy on disk differs.
        """
        resolve_encryption_policy(
            datasite_settings_path(self.syftbox_folder, self.peer_store.email),
            self.peer_store.encryption_policy,
        )

    def validate_peer_ready(self, peer_email: str) -> Peer:
        """Return the peer ``peer_email`` if it is approved, else raise.

        If the peer was already approved, or already waiting for our approval,
        at the first ``load_peers()`` of this client, warn: the connection can
        be left over from an earlier run, with an account that is not in use
        now. This is a setup check for demos, not authentication.

        Raises:
            PeerNotReadyError: the peer did not approve the request yet, or
                this client cannot read its peer info yet.
            PeerSetupError: the peer is unknown or rejected, waits for this
                client to approve its request, or runs an unsupported release.
        """
        peer = self.get_cached_peer(peer_email)
        if peer is None:
            raise PeerSetupError(
                f"{peer_email} is not a peer. Check the email, or add it with "
                f"client.add_peer({peer_email!r})."
            )
        if peer.is_requested_by_peer:
            raise PeerSetupError(
                f"{peer_email} is not approved yet: approve it with "
                f"client.approve_peer_request({peer_email!r})."
            )
        if peer.is_requested_by_me:
            raise PeerNotReadyError(
                f"{peer_email} has not approved the request yet. Check the email, "
                "and make sure that the peer approved the request."
            )
        if not peer.is_approved:
            raise PeerSetupError(
                f"{peer_email} is not approved (state: {peer.state.value})."
            )
        if not self.peer_store.knows_whether_pair_encrypts(peer):
            self._raise_peer_info_unknown(peer_email)
        self._warn_if_known_at_start(peer_email)
        return peer

    def _raise_peer_info_unknown(self, peer_email: str) -> NoReturn:
        """Raise for an approved peer whose peer info this client does not know.

        Raises:
            PeerSetupError: the peer info file is from an unsupported release.
            PeerNotReadyError: the peer info file cannot be read yet.
        """
        if peer_email in self._unreadable_peer_info:
            raise PeerSetupError(
                unsupported_peer_reason(
                    peer_email, self._unreadable_peer_info[peer_email]
                )
            )
        raise PeerNotReadyError(
            f"{peer_email} approved the request, but this client cannot read "
            "its peer info file yet."
        )

    def _warn_if_known_at_start(self, peer_email: str) -> None:
        """Warn if ``peer_email`` was connected, or waiting, at the first load."""
        peer = self.get_cached_peer(peer_email)
        state = peer.state_at_start if peer is not None else None
        if state is None:
            return
        found = (
            "was already connected"
            if state == PeerState.ACCEPTED
            else "sent its request"
        )
        warnings.warn(
            f"{peer_email} {found} before this client started. If this email "
            "is wrong, the connection can be left over from an earlier run."
        )

    def forget_states_at_start(self) -> None:
        """Count no peer as there at start, for the rest of this session.

        Call it after this client deletes its state. Its peers then connect
        again from nothing, so ``validate_peer_ready`` does not warn about them.
        """
        self._first_load_done = True
        for peer in self.peer_store.peers:
            peer.state_at_start = None

    def check_peer_request_exists(self, email: str) -> bool:
        """Check if a peer request exists for the given email."""
        return any(p.email == email for p in self.requested_by_peer_peers)

    def approve_peer_request(
        self,
        email_or_peer: str | Peer,
        verbose: bool = True,
        peer_must_exist: bool = True,
    ):
        """Approve a pending peer request.

        Validates the request exists, then delegates to add_peer(force=True).
        """
        email = email_or_peer if isinstance(email_or_peer, str) else email_or_peer.email

        peer = self.get_cached_peer(email)
        if peer and peer.is_approved:
            if verbose:
                print(f"Peer {email} is already approved, skipping")
            return

        peer_can_approve = peer and peer.state == PeerState.REQUESTED_BY_PEER
        if not peer_can_approve:
            self.load_peers()
            peer = self.get_cached_peer(email)
            peer_can_approve = peer and peer.state == PeerState.REQUESTED_BY_PEER
        if peer_must_exist and not peer_can_approve:
            raise ValueError(
                f"Peer {email} not found in pending requests. "
                f"Use client.peers to see current requests."
            )

        self.add_peer(email, force=True, verbose=False)
        if verbose:
            print(f"Approved peer request from {email}")

    def reject_peer_request(self, email_or_peer: str | Peer):
        """Reject a pending peer request."""
        email = email_or_peer if isinstance(email_or_peer, str) else email_or_peer.email

        peer = self.get_cached_peer(email)
        if not peer or not peer.is_requested_by_peer:
            raise ValueError(
                f"Peer {email} not found in pending requests. "
                f"Use client.peers to see current requests."
            )

        self.connection_router.update_peer_state(email, PeerState.REJECTED.value)
        peer.state = PeerState.REJECTED
        print(f"Rejected peer request from {email}")

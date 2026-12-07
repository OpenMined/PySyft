import logging
import tarfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path
from typing import Callable, Dict, List

from pydantic import BaseModel, Field

from syft.sync.checkpoints.checkpoint import (
    DEFAULT_CHECKPOINT_EVENT_THRESHOLD,
    Checkpoint,
    CheckpointFile,
)
from syft.sync.checkpoints.rolling_state import RollingState
from syft.sync.connections.connection_router import ConnectionRouter
from syft.sync.connections.exceptions import ConnectionUnavailableError
from syft.sync.connections.protocols import OUTBOX_LOOKBACK_SECONDS
from syft.sync.events.file_change_event import (
    FileChangeEvent,
    FileChangeEventsMessage,
    FileChangeEventsMessageFileName,
)
from syft.sync.sync.caches.cache_file_writer_connection import (
    CacheFileConnection,
    FSFileConnection,
    InMemoryCacheFileConnection,
)
from syft.sync.sync.collection_spec import CollectionSyncSpec
from syft.sync.sync.constants import (
    CACHE_DIR,
    WATCHER_CHECKPOINT_FILE_NAME,
    WATCHER_ROLLING_STATE_FILE_NAME,
    WATCHER_CHECKPOINT_STATE_DIR,
)
from syft.sync.utils.file_content import content_bytes

logger = logging.getLogger(__name__)

# What reading a damaged local copy of the checkpoint state raises: a broken
# archive, broken JSON, or a version from a later client.
UNREADABLE_LOCAL_CHECKPOINT_STATE_ERRORS = (
    ValueError,
    OSError,
    EOFError,
    KeyError,
    tarfile.TarError,
)


def _is_within_peer_datasite(event: FileChangeEvent, peer_email: str) -> bool:
    """Whether ``event`` targets a file under ``<syftbox>/<peer_email>/``.

    Both emails are lowercase from the moment they are parsed, so they compare
    exactly. The path must stay inside the mirror: the file connection only
    guards the syftbox root, so a ``..`` segment could still reach another
    datasite's folder.
    """
    if event.datasite_email != peer_email:
        return False
    path = event.path_in_datasite
    return not path.is_absolute() and ".." not in path.parts


def _is_in_datasite(path_in_syftbox: Path, peer_email: str) -> bool:
    """Whether ``path_in_syftbox`` is under the mirror of ``peer_email``'s datasite."""
    parts = path_in_syftbox.parts
    return bool(parts) and parts[0] == peer_email


def _sent_at(msg_id: str) -> float:
    """The send time in the name of an events message."""
    return FileChangeEventsMessageFileName.from_string(msg_id).timestamp


def _events_within_peer_datasite(
    events: List[FileChangeEvent], peer_email: str
) -> List[FileChangeEvent]:
    """The events of ``events`` that target ``peer_email``'s datasite; log the rest."""
    accepted = []
    for event in events:
        # The event's own datasite_email comes from the peer, so check it.
        if _is_within_peer_datasite(event, peer_email):
            accepted.append(event)
        else:
            logger.warning(
                f"Dropping event from {peer_email} aimed at "
                f"{event.path_in_syftbox}: a peer may only change files "
                "under its own datasite"
            )
    return accepted


SECONDS_BEFORE_SYNCING_DOWN = 0


class DataSiteWatcherCacheConfig(BaseModel):
    email: str = ""
    use_in_memory_cache: bool = True
    # Keep the state received from each DO in the DS's storage, and restore it
    # when the DO is loaded as a peer. Off for a DS that can never restore it,
    # as an enclave with a new key at each boot.
    persist_watcher_state: bool = True
    syftbox_folder: Path | None = None
    # Collections to sync down (prefix + local subpath per collection type)
    collection_specs: list[CollectionSyncSpec] = []
    # Refuse a change or a delete of a file that the DS already has in an
    # immutable collection, so a DO cannot replace data it shared, such as a
    # private dataset in an enclave. On by default.
    freeze_private_datasets: bool = True


class DataSiteWatcherCache(BaseModel):
    file_connection: CacheFileConnection = Field(
        default_factory=InMemoryCacheFileConnection
    )
    # Writes the local copy of the checkpoint state of each peer, next to the
    # copy on the DS's Drive. The checkpoint state is the checkpoint and the
    # rolling state: ``<peer email>/checkpoint.tar.gz`` and
    # ``<peer email>/rolling_state.tar.gz``, compressed and not encrypted.
    local_checkpoint_state_writer: CacheFileConnection = Field(
        default_factory=InMemoryCacheFileConnection
    )

    file_hashes: Dict[str, int] = {}
    current_check_point: str = None
    connection_router: ConnectionRouter
    last_sync: datetime | None = None
    seconds_before_syncing_down: int = SECONDS_BEFORE_SYNCING_DOWN
    peers: List[str] = []
    # Whether the state received from each peer is saved in the DS's storage.
    persist_watcher_state: bool
    # The changes from each peer since its checkpoint, and the ids of the
    # events messages received from it lately.
    rolling_state_per_peer: Dict[str, RollingState] = {}
    # Base syftbox folder
    syftbox_folder: Path | None = None
    # Collections to sync down (prefix + local subpath per collection type)
    collection_specs: list[CollectionSyncSpec] = []
    # Cache of collection hashes: path -> content_hash
    collection_hashes: Dict[Path, str] = {}
    # Whether a file in an immutable collection keeps the first copy received.
    freeze_private_datasets: bool

    @classmethod
    def from_config(
        cls, config: DataSiteWatcherCacheConfig, connection_router: ConnectionRouter
    ):
        """``config`` holds plain values only. ``connection_router`` is live and
        shared with the other parts of the manager, so the caller builds it
        once and passes it in next to the config (see
        ``SyftboxManager.from_config``)."""
        if config.use_in_memory_cache:
            cache = cls(
                file_connection=InMemoryCacheFileConnection[str](),
                local_checkpoint_state_writer=InMemoryCacheFileConnection[bytes](),
                connection_router=connection_router,
                syftbox_folder=config.syftbox_folder,
                collection_specs=config.collection_specs,
                persist_watcher_state=config.persist_watcher_state,
                freeze_private_datasets=config.freeze_private_datasets,
            )
        else:
            if config.syftbox_folder is None:
                raise ValueError("syftbox_folder is required for non-in-memory cache")

            # A cache that saves no state never writes a local copy, so it
            # keeps none on disk.
            local_checkpoint_state_writer = (
                FSFileConnection(
                    base_dir=config.syftbox_folder
                    / CACHE_DIR
                    / WATCHER_CHECKPOINT_STATE_DIR
                )
                if config.persist_watcher_state
                else InMemoryCacheFileConnection[bytes]()
            )
            cache = cls(
                file_connection=FSFileConnection(base_dir=config.syftbox_folder),
                local_checkpoint_state_writer=local_checkpoint_state_writer,
                connection_router=connection_router,
                syftbox_folder=config.syftbox_folder,
                collection_specs=config.collection_specs,
                persist_watcher_state=config.persist_watcher_state,
                freeze_private_datasets=config.freeze_private_datasets,
            )
            cache._load_collection_hashes_from_disk()
        return cache

    def _load_collection_hashes_from_disk(self):
        """Scan local collection directories and compute hashes to populate collection_hashes."""
        for collection_path in self._get_local_collection_folders():
            content_hash = self._compute_local_collection_hash(collection_path)
            if content_hash:
                self.collection_hashes[collection_path] = content_hash

    def get_collection_owner_email(self, collection_path: Path) -> str:
        """Extract the owner email from a collection path."""
        return collection_path.relative_to(self.syftbox_folder).parts[0]

    def get_collection_path(
        self, owner_email: str, tag: str, local_subpath: Path
    ) -> Path | None:
        """Get the full path to a collection for a given owner, tag and subpath."""
        if self.syftbox_folder is None:
            return None
        return self.syftbox_folder / owner_email / local_subpath / tag

    def _get_local_collection_folders(self):
        """Yield paths to all local collection folders, in every layout of every spec."""
        if self.syftbox_folder is None or not self.syftbox_folder.exists():
            return

        for spec in self.collection_specs:
            if spec.owner_only:
                # Owner-only collections (e.g. private data) are never pulled from
                # peers, so the peer-facing watcher does not track them locally.
                continue
            for email_dir in self.syftbox_folder.iterdir():
                if not email_dir.is_dir() or "@" not in email_dir.name:
                    continue
                for layout in spec.layouts:
                    collections_dir = email_dir / layout.local_subpath
                    if not collections_dir.exists():
                        continue
                    for tag_dir in collections_dir.iterdir():
                        if tag_dir.is_dir():
                            yield tag_dir

    def _compute_local_collection_hash(self, collection_path: Path) -> str | None:
        """Compute content hash from local collection files on disk."""
        from syft.sync.file_utils import compute_directory_hash

        return compute_directory_hash(collection_path)

    def clear_cache(self):
        self.file_connection.clear_cache()
        self.local_checkpoint_state_writer.clear_cache()
        self.file_hashes = {}
        self.last_sync = None
        self.peers = []
        self.current_check_point = None
        self.rolling_state_per_peer = {}
        self.collection_hashes = {}

    def delete_peer_data(self, peer_email: str) -> None:
        """Delete everything received from ``peer_email``: its files, and its
        state here, in the local copy and on the DS's Drive. The next
        ``sync_down`` lists the whole outbox of the peer again."""
        self._delete_datasite_files(peer_email)
        self.rolling_state_per_peer.pop(peer_email, None)
        self._delete_local_checkpoint_state(peer_email)
        if self.persist_watcher_state:
            self.connection_router.watcher_delete_saved_state(peer_email)
        self.file_hashes = {
            path: file_hash
            for path, file_hash in self.file_hashes.items()
            if not _is_in_datasite(Path(path), peer_email)
        }
        self.collection_hashes = {
            path: content_hash
            for path, content_hash in self.collection_hashes.items()
            if self.get_collection_owner_email(path) != peer_email
        }

    def _delete_datasite_files(self, peer_email: str) -> None:
        """Delete the mirrored files of ``peer_email``."""
        for path in self.file_connection.get_keys():
            if _is_in_datasite(Path(path), peer_email):
                self.file_connection.delete_file(path)

    def _delete_local_checkpoint_state(self, peer_email: str) -> None:
        """Delete the local copy of the checkpoint state of ``peer_email``."""
        for name in (WATCHER_CHECKPOINT_FILE_NAME, WATCHER_ROLLING_STATE_FILE_NAME):
            path = self._local_checkpoint_state_path(peer_email, name)
            self.local_checkpoint_state_writer.delete_file(path)

    def sync_down(self, peer_email: str) -> int:
        """Apply the events messages of ``peer_email`` not received yet: those
        after the last one, and any that landed late. Returns the number of
        events applied. A message that can never be read is passed over, so it
        does not hold back the later ones.

        A cache that saves its state saves the state of ``peer_email`` before
        it marks the messages processed."""
        received_msg_ids = self._rolling_state_local(peer_email).received_msg_ids
        received = self.connection_router.watcher_receive_events_messages(
            peer_email,
            after=max(received_msg_ids, key=_sent_at, default=None),
            already_received=set(received_msg_ids),
        )
        event_count = 0
        for raw, event_message in received:
            if event_message is not None:
                self.apply_event_message(event_message, peer_email)
                event_count += len(event_message.events)
            self._record_received(peer_email, raw.msg_id)
        if received and self.persist_watcher_state:
            self._save_checkpoint_state(peer_email)
        self.connection_router.mark_all_processed([raw for raw, _ in received])

        self.last_sync = datetime.now()
        return event_count

    def _record_received(self, peer_email: str, msg_id: str) -> None:
        """Add ``msg_id`` to the received ids of ``peer_email``. Drop the ids
        sent more than ``OUTBOX_LOOKBACK_SECONDS`` before the newest: the outbox
        is never listed that far back again."""
        rolling_state = self._rolling_state_local(peer_email)
        received_msg_ids = {*rolling_state.received_msg_ids, msg_id}
        newest_sent_at = max(
            _sent_at(received_msg_id) for received_msg_id in received_msg_ids
        )
        oldest_listed_at = newest_sent_at - OUTBOX_LOOKBACK_SECONDS
        rolling_state.received_msg_ids = sorted(
            (
                received_msg_id
                for received_msg_id in received_msg_ids
                if _sent_at(received_msg_id) >= oldest_listed_at
            ),
            key=_sent_at,
        )

    def apply_event_message(
        self, event_message: FileChangeEventsMessage, peer_email: str
    ) -> None:
        """Apply the events ``peer_email`` published in its outbox.

        Every event names its own target (``datasite_email`` and
        ``path_in_datasite``), and both fields come from the peer. A peer may
        only change files under its own datasite, mirrored locally at
        ``<syftbox>/<peer_email>/``, so an event aimed anywhere else is dropped
        before it reaches the local file connection.

        The checkpoint state of ``peer_email`` holds only the accepted events,
        so a restore never writes a dropped event.
        """
        # Trusted: this DS owns the outbox folder and only peer_email can write to it.
        accepted = _events_within_peer_datasite(event_message.events, peer_email)
        for event in accepted:
            if self._write_denied(event):
                continue
            self._apply_event(event)
            if self.persist_watcher_state:
                self._rolling_state_local(peer_email).add_event(event)

    def _write_denied(self, event: FileChangeEvent) -> bool:
        """Whether ``event`` changes or deletes a file that this cache already
        has in an immutable collection, with ``freeze_private_datasets`` on.

        This is mainly for an enclave. It receives each DO's private dataset
        files through this watcher, and keeps the first copy it gets, so a DO
        cannot swap its data afterwards. The flag is on by default: private
        dataset files only reach a watcher when a DO shares them with an
        enclave, so no other client needs it off."""
        has_file = Path(event.path_in_syftbox) in self.file_hashes
        immutable_subpaths = [
            spec.local_subpath for spec in self.collection_specs if spec.immutable
        ]
        in_immutable_collection = any(
            event.path_in_datasite.is_relative_to(subpath)
            for subpath in immutable_subpaths
        )
        denied = self.freeze_private_datasets and has_file and in_immutable_collection
        if denied:
            action = "delete" if event.is_deleted else "change"
            logger.warning(
                f"Refused to {action} {event.path_in_syftbox} for "
                f"{event.datasite_email}: the file is in an immutable collection "
                "and was already received, so it cannot change"
            )
        return denied

    def _apply_event(self, event: FileChangeEvent) -> None:
        path = str(event.path_in_syftbox)
        # Normalize path to Path object for consistency in file_hashes dict
        path_key = Path(event.path_in_syftbox)
        if event.is_deleted:
            self.file_connection.delete_file(path)
            self.file_hashes.pop(path_key, None)
        else:
            self.file_connection.write_file(path, event.content)
            self.file_hashes[path_key] = event.new_hash

    # --- State saved in the DS's storage ---

    def has_peer_state(self, peer_email: str) -> bool:
        """Whether ``init_peer_states`` set up the state of ``peer_email``."""
        return peer_email in self.rolling_state_per_peer

    def init_peer_states(self, peer_emails: list[str]) -> None:
        """Set up the state of each of ``peer_emails``: restore the files, their
        hashes and the received message ids it saved, or start an empty rolling
        state. A cache that saves no state starts every peer empty.

        Raises:
            ValueError: if this DS key cannot decrypt the checkpoint state on Drive,
                or a later client saved it.
            ConnectionUnavailableError: if Drive cannot be reached and a peer
                has no local copy that can be read.
        """
        if self.persist_watcher_state:
            self._restore_checkpoint_states(peer_emails)
        for peer_email in peer_emails:
            # 0.0 means no checkpoint yet, as for the DO's own rolling state.
            self.rolling_state_per_peer.setdefault(
                peer_email,
                RollingState(email=peer_email, base_checkpoint_timestamp=0.0),
            )

    def _restore_checkpoint_states(self, peer_emails: list[str]) -> None:
        """Restore the checkpoint state of each of ``peer_emails``. It comes from
        Drive, which keeps it through a Colab runtime reset, and the local copy
        is then made to match. It comes from the local copy when Drive has no
        checkpoint state for the peer, or cannot be reached.

        Drive is listed once, so a peer without checkpoint state there costs no further
        API call.
        """
        try:
            peers_on_drive = set(
                self.connection_router.watcher_peers_with_saved_state()
            )
        except ConnectionUnavailableError as drive_error:
            self._restore_local_checkpoint_states_without_drive(
                peer_emails, drive_error
            )
            return
        for peer_email in peer_emails:
            if peer_email in peers_on_drive:
                self._restore_drive_checkpoint_state(peer_email)
            elif self._has_local_checkpoint_state(peer_email):
                self._restore_local_checkpoint_state(peer_email)

    def _restore_drive_checkpoint_state(self, peer_email: str) -> None:
        """Restore ``peer_email`` from its checkpoint state on Drive, and make the
        local copy hold the same checkpoint state."""
        checkpoint = self.connection_router.watcher_load_checkpoint(peer_email)
        rolling_state = self.connection_router.watcher_load_rolling_state(peer_email)
        self._replace_local_checkpoint_state(peer_email, checkpoint, rolling_state)
        self._apply_checkpoint_state(peer_email, checkpoint, rolling_state)

    def _restore_local_checkpoint_state(self, peer_email: str) -> None:
        """Restore ``peer_email`` from its local copy. Drive has no checkpoint
        state for it, so a local copy that cannot be read is logged, and the peer starts
        with no state."""
        try:
            checkpoint, rolling_state = self._load_local_checkpoint_state(peer_email)
        except UNREADABLE_LOCAL_CHECKPOINT_STATE_ERRORS as e:
            logger.warning(
                f"Could not read the local copy of the checkpoint state of "
                f"{peer_email}, so it starts with no state: {e}"
            )
            return
        self._apply_checkpoint_state(peer_email, checkpoint, rolling_state)

    def _restore_local_checkpoint_states_without_drive(
        self, peer_emails: list[str], drive_error: ConnectionUnavailableError
    ) -> None:
        """Restore each of ``peer_emails`` from its local copy, because Drive
        cannot be reached.

        Raises:
            ConnectionUnavailableError: ``drive_error``, if a peer has no local
                copy that can be read. What Drive holds for it is then unknown,
                and a peer started with no state would overwrite it at the next
                save.
        """
        logger.warning(
            f"Could not reach Drive, so the checkpoint state is restored from the "
            f"local copy: {drive_error}"
        )
        for peer_email in peer_emails:
            if not self._has_local_checkpoint_state(peer_email):
                raise drive_error
            try:
                checkpoint, rolling_state = self._load_local_checkpoint_state(
                    peer_email
                )
            except UNREADABLE_LOCAL_CHECKPOINT_STATE_ERRORS as e:
                raise drive_error from e
            self._apply_checkpoint_state(peer_email, checkpoint, rolling_state)

    def _apply_checkpoint_state(
        self,
        peer_email: str,
        checkpoint: Checkpoint | None,
        rolling_state: RollingState | None,
    ) -> None:
        """Write the files of ``checkpoint`` and apply the changes of
        ``rolling_state``, each one only if there is one. The checkpoint goes
        first, because the rolling state holds the changes after it."""
        if checkpoint is not None:
            self._restore_checkpoint(checkpoint)
        if rolling_state is not None:
            self._restore_rolling_state(peer_email, rolling_state)

    def _restore_checkpoint(self, checkpoint: Checkpoint) -> None:
        """Write the files of ``checkpoint``."""
        for file in checkpoint.files:
            self._restore_checkpoint_file(checkpoint.email, file)

    def _restore_rolling_state(
        self, peer_email: str, rolling_state: RollingState
    ) -> None:
        """Apply the changes of ``rolling_state``, and record the message ids
        it received."""
        for event in rolling_state.events:
            self._apply_event(event)
        self.rolling_state_per_peer[peer_email] = rolling_state

    def _restore_checkpoint_file(
        self, datasite_email: str, file: CheckpointFile
    ) -> None:
        path_in_syftbox = Path(datasite_email) / file.path
        self.file_connection.write_file(str(path_in_syftbox), file.content)
        self.file_hashes[path_in_syftbox] = file.hash

    def _save_checkpoint_state(self, peer_email: str) -> None:
        """Save the rolling state of ``peer_email`` in the local copy and on
        the DS's Drive. At ``DEFAULT_CHECKPOINT_EVENT_THRESHOLD`` paths, fold
        it into the checkpoint."""
        self._save_rolling_state(peer_email)
        if (
            self._rolling_state_local(peer_email).event_count
            >= DEFAULT_CHECKPOINT_EVENT_THRESHOLD
        ):
            # this only runs once 50 events have built up
            self._fold_rolling_state_into_checkpoint(peer_email)

    def _fold_rolling_state_into_checkpoint(self, peer_email: str) -> None:
        """Merge the changes since the checkpoint into it, then save a rolling
        state with no changes and the same received ids. A deleted path leaves
        the checkpoint.

        The checkpoint comes from the local copy, which holds the same one as
        Drive, so a fold downloads nothing."""
        rolling_state = self._rolling_state_local(peer_email)
        checkpoint = self._read_local_checkpoint(peer_email)
        if checkpoint is None:
            checkpoint = Checkpoint(email=peer_email)
        folded = checkpoint.with_events(rolling_state.events)
        # The checkpoint goes first. After a stop between the two saves, the old
        # rolling state only repeats changes that the checkpoint has.
        self._save_checkpoint(peer_email, folded)
        self.rolling_state_per_peer[peer_email] = RollingState(
            email=peer_email,
            base_checkpoint_timestamp=folded.timestamp,
            received_msg_ids=rolling_state.received_msg_ids,
        )
        self._save_rolling_state(peer_email)

    def _save_checkpoint(self, peer_email: str, checkpoint: Checkpoint) -> None:
        """Save ``checkpoint`` in the local copy, then on the DS's Drive."""
        self._write_local_checkpoint(peer_email, checkpoint)
        self.connection_router.watcher_save_checkpoint(peer_email, checkpoint)

    def _save_rolling_state(self, peer_email: str) -> None:
        """Save the rolling state of ``peer_email`` in the local copy, then on
        the DS's Drive."""
        rolling_state = self._rolling_state_local(peer_email)
        self._write_local_rolling_state(peer_email, rolling_state)
        self.connection_router.watcher_save_rolling_state(peer_email, rolling_state)

    # --- The local copy of the checkpoint state ---

    @staticmethod
    def _local_checkpoint_state_path(peer_email: str, file_name: str) -> str:
        """The path of ``file_name`` of ``peer_email`` in the local copy."""
        return f"{peer_email}/{file_name}"

    def _has_local_checkpoint_state(self, peer_email: str) -> bool:
        """Whether the local copy holds a checkpoint or a rolling state of
        ``peer_email``."""
        return any(
            self.local_checkpoint_state_writer.has_file(
                self._local_checkpoint_state_path(peer_email, name)
            )
            for name in (WATCHER_CHECKPOINT_FILE_NAME, WATCHER_ROLLING_STATE_FILE_NAME)
        )

    def _load_local_checkpoint_state(
        self, peer_email: str
    ) -> tuple[Checkpoint | None, RollingState | None]:
        """The checkpoint and the rolling state of ``peer_email`` in the local
        copy, each None when there is none.

        Raises:
            One of ``UNREADABLE_LOCAL_CHECKPOINT_STATE_ERRORS``: if a file is
                damaged, or a later client wrote it.
        """
        checkpoint = self._read_local_checkpoint(peer_email)
        path = self._local_checkpoint_state_path(
            peer_email, WATCHER_ROLLING_STATE_FILE_NAME
        )
        if not self.local_checkpoint_state_writer.has_file(path):
            return checkpoint, None
        data = self._read_local_file(path)
        return checkpoint, RollingState.from_compressed_data(data)

    def _read_local_checkpoint(self, peer_email: str) -> Checkpoint | None:
        """The checkpoint of ``peer_email`` in the local copy, or None."""
        path = self._local_checkpoint_state_path(
            peer_email, WATCHER_CHECKPOINT_FILE_NAME
        )
        if not self.local_checkpoint_state_writer.has_file(path):
            return None
        return Checkpoint.from_compressed_data(self._read_local_file(path))

    def _read_local_file(self, path: str) -> bytes:
        """The bytes of ``path`` in the local copy. The file connection returns
        bytes that read as UTF-8 as text, which only a damaged file does."""
        return content_bytes(self.local_checkpoint_state_writer.read_file(path))

    def _replace_local_checkpoint_state(
        self,
        peer_email: str,
        checkpoint: Checkpoint | None,
        rolling_state: RollingState | None,
    ) -> None:
        """Make the local copy of ``peer_email`` hold ``checkpoint`` and
        ``rolling_state``, and nothing else."""
        self.local_checkpoint_state_writer.delete_directory(peer_email)
        if checkpoint is not None:
            self._write_local_checkpoint(peer_email, checkpoint)
        if rolling_state is not None:
            self._write_local_rolling_state(peer_email, rolling_state)

    def _write_local_checkpoint(self, peer_email: str, checkpoint: Checkpoint) -> None:
        self.local_checkpoint_state_writer.write_file(
            self._local_checkpoint_state_path(peer_email, WATCHER_CHECKPOINT_FILE_NAME),
            checkpoint.as_compressed_data(),
        )

    def _write_local_rolling_state(
        self, peer_email: str, rolling_state: RollingState
    ) -> None:
        self.local_checkpoint_state_writer.write_file(
            self._local_checkpoint_state_path(
                peer_email, WATCHER_ROLLING_STATE_FILE_NAME
            ),
            rolling_state.as_compressed_data(),
        )

    def _rolling_state_local(self, peer_email: str) -> RollingState:
        """The changes from ``peer_email`` since its checkpoint, as held in
        memory. ``_save_rolling_state`` writes them to the DS's storage.

        Raises:
            KeyError: if ``init_peer_states`` did not set up ``peer_email``.
        """
        if peer_email not in self.rolling_state_per_peer:
            raise KeyError(
                f"The watcher state of {peer_email} is not set up; "
                "call init_peer_states first."
            )
        return self.rolling_state_per_peer[peer_email]

    def sync_down_if_needed(self, peer_email: str):
        if self.last_sync is None:
            self.sync_down(peer_email)

        time_since_last_sync = datetime.now() - self.last_sync
        if time_since_last_sync > timedelta(seconds=SECONDS_BEFORE_SYNCING_DOWN):
            self.sync_down(peer_email)

    def current_hash_for_file(self, path: str) -> int | None:
        for peer in self.peers:
            self.sync_down_if_needed(peer)
        return self.file_hashes.get(path, None)

    def _select_collections_to_sync(
        self, spec: CollectionSyncSpec, collections: list[dict]
    ) -> list[dict]:
        """Keep one collection per tag: the newest layout this client reads.

        An owner publishes a collection once for each layout its audience reads.
        This client takes the newest of those it reads, and warns about the rest.
        """
        best: dict[tuple[str, str], dict] = {}
        for collection in collections:
            variant = collection.get("variant", "")
            if spec.rank_of(variant) < 0:
                logger.warning(
                    "Skipping '%s' from %s: it uses the %r layout of %s, which "
                    "this client does not read.",
                    collection["tag"],
                    collection["owner_email"],
                    variant,
                    spec.prefix,
                )
                continue
            key = (collection["owner_email"], collection["tag"])
            current = best.get(key)
            if current is None or spec.rank_of(variant) > spec.rank_of(
                current.get("variant", "")
            ):
                best[key] = collection
        return list(best.values())

    def _collection_path_of(self, spec: CollectionSyncSpec, collection: dict):
        """The local path a listed collection syncs to, or None without a syftbox."""
        layout = spec.layout_for(collection.get("variant", ""))
        if layout is None:
            return None
        return self.get_collection_path(
            collection["owner_email"], collection["tag"], layout.local_subpath
        )

    def _cleanup_stale_collections(
        self,
        spec: CollectionSyncSpec,
        peer_email: str,
        selected_collections: list[dict],
        remote_collections: list[dict],
    ):
        """Remove local collections this client no longer syncs from a peer.

        Two cases get removed: the owner deleted the collection, and this client
        now reads a newer layout of it. The second case would otherwise leave the
        older copy on disk, where a scan finds the same collection twice.

        A collection the owner still publishes, but in no layout this client
        reads, is kept: the copy on disk is then the last one this client could
        read. ``_select_collections_to_sync`` already logged why it is not
        refreshed.
        """
        layout_parents = set()
        if self.syftbox_folder is not None:
            layout_parents = {
                self.syftbox_folder / peer_email / layout.local_subpath
                for layout in spec.layouts
            }
        selected_paths = {
            self._collection_path_of(spec, c) for c in selected_collections
        }
        published = {(c["owner_email"], c["tag"]) for c in remote_collections}
        readable = {(c["owner_email"], c["tag"]) for c in selected_collections}

        for local_collection_path in list(self.collection_hashes.keys()):
            owner_email = self.get_collection_owner_email(local_collection_path)
            if owner_email != peer_email:
                continue
            # Only consider collections that live under one of this spec's layouts.
            if layout_parents and local_collection_path.parent not in layout_parents:
                continue
            if local_collection_path in selected_paths:
                continue
            # The last path segment is the tag, in every layout.
            collection = (owner_email, local_collection_path.name)
            if collection in published and collection not in readable:
                continue
            del self.collection_hashes[local_collection_path]
            if self.syftbox_folder is not None:
                try:
                    rel_path = local_collection_path.relative_to(self.syftbox_folder)
                    self.file_connection.delete_directory(str(rel_path))
                except ValueError:
                    pass

    def sync_down_collections(self, peer_email: str):
        """
        Sync collections from peer across all configured specs.
        Separate from message sync. Uses hash to skip unchanged collections.
        """
        for spec in self.collection_specs:
            if spec.owner_only:
                # Never pull owner-only collections (e.g. private data) from a peer.
                continue
            # Every layout the peer published; the prefix matches all of them.
            collections = self.connection_router.watcher_list_collections(spec.prefix)

            # Filter by peer, then take one layout for each collection
            published = [c for c in collections if c["owner_email"] == peer_email]
            peer_collections = self._select_collections_to_sync(spec, published)

            self._cleanup_stale_collections(
                spec, peer_email, peer_collections, published
            )

            for collection in peer_collections:
                owner_email = collection["owner_email"]
                tag = collection["tag"]
                content_hash = collection["content_hash"]
                layout = spec.layout_for(collection.get("variant", ""))

                # Check if hash changed - skip download if unchanged
                collection_path = self.get_collection_path(
                    owner_email, tag, layout.local_subpath
                )
                if collection_path is None:
                    continue
                cached_hash = self.collection_hashes.get(collection_path)
                if cached_hash == content_hash:
                    continue

                # Download collection files
                files = self.connection_router.watcher_download_collection(
                    spec.wire_prefix(layout.variant), tag, content_hash, owner_email
                )

                # Write files to local cache (path relative to syftbox_folder)
                for file_name, content in files.items():
                    rel_path = f"{owner_email}/{layout.local_subpath}/{tag}/{file_name}"
                    self.file_connection.write_file(rel_path, content)

                # Update hash cache
                self.collection_hashes[collection_path] = content_hash

    def sync_down_collections_parallel(
        self,
        peer_email: str,
        executor: ThreadPoolExecutor,
        download_fn: Callable[[str], bytes],
    ):
        """
        Sync collections from peer with parallel file downloads, across all specs.
        For each spec, downloads all files from all collections in a single
        parallel batch.
        """
        for spec in self.collection_specs:
            if spec.owner_only:
                # Never pull owner-only collections (e.g. private data) from a peer.
                continue
            collections = self.connection_router.watcher_list_collections(spec.prefix)
            published = [c for c in collections if c["owner_email"] == peer_email]
            peer_collections = self._select_collections_to_sync(spec, published)

            self._cleanup_stale_collections(
                spec, peer_email, peer_collections, published
            )

            # Gather all files to download across all collections for this spec
            all_downloads = []  # List of (collection_info, file_metadata)
            collections_to_update = []

            for collection in peer_collections:
                owner_email = collection["owner_email"]
                tag = collection["tag"]
                content_hash = collection["content_hash"]
                layout = spec.layout_for(collection.get("variant", ""))

                # Check if hash changed - skip download if unchanged
                collection_path = self.get_collection_path(
                    owner_email, tag, layout.local_subpath
                )
                if collection_path is None:
                    continue
                cached_hash = self.collection_hashes.get(collection_path)
                if cached_hash == content_hash:
                    continue

                # Get file metadata (no download yet)
                file_metadatas = (
                    self.connection_router.watcher_get_collection_file_metadatas(
                        spec.wire_prefix(layout.variant),
                        tag,
                        content_hash,
                        owner_email,
                    )
                )

                if not file_metadatas:
                    continue

                collections_to_update.append(collection)
                for metadata in file_metadatas:
                    all_downloads.append((collection, metadata))

            if not all_downloads:
                continue

            # Download all files from all collections in parallel
            file_ids = [metadata["file_id"] for _, metadata in all_downloads]
            downloaded_contents = list(executor.map(download_fn, file_ids))

            # Write files to local cache (path relative to syftbox_folder)
            for (collection, metadata), content in zip(
                all_downloads, downloaded_contents
            ):
                owner_email = collection["owner_email"]
                tag = collection["tag"]
                file_name = metadata["file_name"]
                subpath = spec.layout_for(collection.get("variant", "")).local_subpath
                rel_path = f"{owner_email}/{subpath}/{tag}/{file_name}"
                self.file_connection.write_file(rel_path, content)

            # Update hash cache for all collections in this spec
            for collection in collections_to_update:
                collection_path = self._collection_path_of(spec, collection)
                if collection_path is not None:
                    self.collection_hashes[collection_path] = collection["content_hash"]

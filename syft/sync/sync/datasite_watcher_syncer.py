import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Iterable

from pydantic import BaseModel, Field, PrivateAttr

from syft.sync.callback_mixin import BaseModelCallbackMixin
from syft.sync.connections.connection_router import ConnectionRouter
from syft.sync.connections.exceptions import ConnectionUnavailableError
from syft.sync.messages.proposed_filechange import (
    ProposedFileChange,
    ProposedFileChangesMessage,
)
from syft.sync.peers.exceptions import SyftPeerNotReadyError
from syft.sync.sync.caches.datasite_watcher_cache import (
    DataSiteWatcherCache,
    DataSiteWatcherCacheConfig,
)
from syft.sync.sync.send_queue import (
    MAX_MESSAGE_SIZE,
    SendQueue,
    datasite_send_queue_path,
    split_by_size,
)


class DatasiteWatcherSyncerConfig(BaseModel):
    syftbox_folder: Path
    email: str
    datasite_watcher_cache_config: DataSiteWatcherCacheConfig = Field(
        default_factory=DataSiteWatcherCacheConfig
    )


class DatasiteWatcherSyncer(BaseModelCallbackMixin):
    """Handles both pushing proposed file changes and pulling from datasite outboxes."""

    class Config:
        arbitrary_types_allowed = True

    syftbox_folder: Path
    email: str
    connection_router: ConnectionRouter
    datasite_watcher_cache: DataSiteWatcherCache
    send_queue: SendQueue

    _executor: ThreadPoolExecutor = PrivateAttr(
        default_factory=lambda: ThreadPoolExecutor(max_workers=10)
    )

    @classmethod
    def from_config(
        cls, config: DatasiteWatcherSyncerConfig, connection_router: ConnectionRouter
    ):
        """``config`` holds plain values only. ``connection_router`` is live and
        shared with the other parts of the manager, so the caller builds it
        once and passes it in next to the config (see
        ``SyftboxManager.from_config``)."""
        return cls(
            syftbox_folder=config.syftbox_folder,
            email=config.email,
            connection_router=connection_router,
            datasite_watcher_cache=DataSiteWatcherCache.from_config(
                config.datasite_watcher_cache_config, connection_router
            ),
            send_queue=SendQueue(
                datasite_send_queue_path(config.syftbox_folder, config.email)
            ),
        )

    # --- Pushing proposed file changes ---

    def get_proposed_file_change_object(
        self,
        relative_path: Path,
        content: str | bytes,
        datasite_email: str | None = None,
    ) -> ProposedFileChange:
        if datasite_email is None:
            datasite_email = self.email
        cache_key = Path(datasite_email) / relative_path
        old_hash = self.datasite_watcher_cache.current_hash_for_file(cache_key)
        return ProposedFileChange(
            datasite_email=datasite_email,
            path_in_datasite=relative_path,
            content=content,
            old_hash=old_hash,
        )

    def push_file_changes(self, paths: list[Path]) -> None:
        """Save a push of ``paths`` for each datasite, then upload the saved
        files to those datasites. The upload reads each file from disk. The
        files that an upload error stops stay saved.

        Each of ``paths`` is a path in the syftbox, ``<datasite email>/...``.

        Raises:
            SyftPeerNotReadyError: when a recipient cannot receive yet.
                ``sync_up`` sends its files later. The other recipients still
                get their files.
            ConnectionUnavailableError: when the backend cannot be reached.
                ``sync_up`` sends the files later.
        """
        recipients = self._queue_paths(paths)
        try:
            not_ready_errors = self._upload_queued(recipients)
        except ConnectionUnavailableError as e:
            raise ConnectionUnavailableError(
                f"{e} The change is saved, and client.sync() sends it."
            ) from e
        if not_ready_errors:
            error = next(iter(not_ready_errors.values()))
            raise SyftPeerNotReadyError(
                error.peer_email,
                cause=error.cause,
                remedy=f"{error.remedy} The change is saved, and client.sync() "
                "sends it once the peer is ready.",
            ) from error

    def _queue_paths(self, paths: list[Path]) -> list[str]:
        """Save ``paths`` in the send queue, as one push per datasite, and
        return those datasites."""
        # Each path goes to the owner of its datasite.
        paths_by_recipient: dict[str, list[Path]] = {}
        for path in paths:
            recipient, *path_in_datasite = path.parts
            paths_by_recipient.setdefault(recipient, []).append(Path(*path_in_datasite))
        for recipient, recipient_paths in paths_by_recipient.items():
            self.send_queue.add(recipient, recipient_paths)
        return list(paths_by_recipient)

    def _record_sent_hashes(self, message: ProposedFileChangesMessage) -> None:
        hashes = self.datasite_watcher_cache.file_hashes
        for fc in message.proposed_file_changes:
            path_key = Path(fc.datasite_email) / fc.path_in_datasite
            if fc.is_deleted:
                hashes.pop(path_key, None)
            else:
                hashes[path_key] = fc.new_hash

    def _upload_queued(
        self, recipients: Iterable[str]
    ) -> dict[str, SyftPeerNotReadyError]:
        """Upload the saved files to each of ``recipients``, oldest push first,
        and remove each file from the send queue once its recipient has it.

        Returns why the files to each recipient that cannot receive yet wait,
        by recipient email. They stay saved.

        Raises:
            ConnectionUnavailableError: when the backend cannot be reached. An
                upload that fails for another reason raises too. The files of
                that message and of the later ones stay saved.
        """
        not_ready_errors = {}
        with self.send_queue.locked():
            for recipient in recipients:
                try:
                    self._upload_queued_to(recipient)
                except SyftPeerNotReadyError as e:
                    not_ready_errors[recipient] = e
        return not_ready_errors

    def _upload_queued_to(self, recipient: str) -> None:
        """Send the saved files to ``recipient`` in messages of at most
        ``MAX_MESSAGE_SIZE``, with one message in memory at a time. A file that
        is gone from disk is not sent."""
        recipient_datasite_entry_ids = self.send_queue.entry_ids_in_datasite(recipient)
        paths = self.send_queue.paths(recipient, recipient_datasite_entry_ids)
        missing_files = [
            p for p in paths if not self._local_path(recipient, p).is_file()
        ]
        if missing_files:
            warnings.warn(
                f"Not sending files to {recipient} that are gone: {missing_files}"
            )
            self.send_queue.remove_paths(
                recipient, recipient_datasite_entry_ids, missing_files
            )
        sized_paths = [
            (p, self._local_path(recipient, p).stat().st_size)
            for p in paths
            if p not in missing_files
        ]
        for message_paths in split_by_size(sized_paths, MAX_MESSAGE_SIZE):
            message = self._message_from_files(recipient, message_paths)
            # The DO refuses a copy that an upload stored before a stop.
            self.connection_router.watcher_send_proposed_file_changes_message(
                recipient, message
            )
            self._record_sent_hashes(message)
            self.send_queue.remove_paths(
                recipient, recipient_datasite_entry_ids, message_paths
            )

    def _message_from_files(
        self, recipient: str, paths: list[Path]
    ) -> ProposedFileChangesMessage:
        """A message that proposes the content on disk of ``paths``, in the
        datasite of ``recipient``."""
        changes = [
            self.get_proposed_file_change_object(
                path, self._read_file(recipient, path), datasite_email=recipient
            )
            for path in paths
        ]
        return ProposedFileChangesMessage(
            sender_email=self.email, proposed_file_changes=changes
        )

    def _read_file(self, recipient: str, path: Path) -> str | bytes:
        """The content of ``path`` in the datasite of ``recipient``: text when
        it is UTF-8, bytes otherwise."""
        raw = self._local_path(recipient, path).read_bytes()
        try:
            return raw.decode("utf-8")
        except UnicodeDecodeError:
            return raw

    def _local_path(self, recipient: str, path: Path) -> Path:
        return self.syftbox_folder / recipient / path

    def sync_up(self) -> None:
        """Upload every saved file. Warn for each recipient that cannot receive
        yet; its files wait for the next sync."""
        not_ready_errors = self._upload_queued(self.send_queue.recipients())
        for recipient, error in not_ready_errors.items():
            warnings.warn(
                f"Changes to {recipient} wait in "
                f"{self.send_queue.recipient_folder(recipient)}: {error}"
            )

    def on_file_change(self, relative_path: Path | str) -> None:
        """Push the change to one file; see ``push_file_changes``."""
        self.push_file_changes([Path(relative_path)])

    # --- Pulling from datasite outboxes ---

    def download_collection_file_with_new_connection(
        self, file_id: str, owner_email: str
    ) -> bytes:
        """Download collection file using a new connection (thread-safe)."""
        collections = (
            self.connection_router.connections.collections_con.clone_for_thread()
        )
        data = collections.fetch_file(file_id)
        data = self.connection_router.peer_store.decrypt_dataset_if_needed(
            owner_email, data
        )
        return data

    def sync_down(self, peer_emails: list[str]):
        for peer_email in peer_emails:
            event_count = self.datasite_watcher_cache.sync_down(peer_email)
            if event_count:
                print(f"Pulled {event_count} inbound event(s) from {peer_email}")
            # Sync collections with parallel download
            self.datasite_watcher_cache.sync_down_collections_parallel(
                peer_email,
                self._executor,
                lambda fid, pe=peer_email: (
                    self.download_collection_file_with_new_connection(fid, pe)
                ),
            )

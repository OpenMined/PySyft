"""The DS's own storage on Google Drive.

The folder /SyftBox/{email}-{version}-watcher-state is shared with nobody. It
holds one folder per DO, and each DO folder holds one checkpoint file and one
rolling-state file. A save replaces the content of the file in place, so a
read gets the old content or the new content, never a mix.
"""

from typing import BinaryIO, cast

from syft.sync.connections.drive.drive_cache import DriveFileFilter
from syft.sync.connections.drive.drive_cached_client import DriveCachedClient
from syft.sync.connections.drive.gdrive_retry import (
    execute_with_retries,
    raise_unavailable,
)
from syft.sync.connections.protocols import WatcherStoreConnection
from syft.sync.sync.constants import (
    WATCHER_CHECKPOINT_FILE_NAME,
    WATCHER_ROLLING_STATE_FILE_NAME,
)
from syft.version import SYFT_VERSION

WATCHER_STATE_FOLDER_SUFFIX = "-watcher-state"


class DriveWatcherStoreConnection(WatcherStoreConnection):
    """The DS's folder in /SyftBox: one checkpoint and one rolling state per DO.

    The Drive client caches the folders and files it finds or creates, so a
    save after the first one is one Drive call."""

    def __init__(self, cached_client: DriveCachedClient):
        self._cached_client = cached_client

    def start(self) -> None:
        self._cached_client.start()

    def clone_for_thread(self) -> "DriveWatcherStoreConnection":
        """A connection over a new Drive client, for use from another thread."""
        return DriveWatcherStoreConnection(self._cached_client.clone_for_thread())

    def reset_caches(self) -> None:
        self._cached_client.reset_caches()

    @raise_unavailable("Could not save the checkpoint to Drive.")
    def put_checkpoint(self, peer: str, source: BinaryIO) -> None:
        self._save_file(peer, WATCHER_CHECKPOINT_FILE_NAME, source)

    @raise_unavailable("Could not read the checkpoint from Drive.")
    def get_checkpoint(self, peer: str, target: BinaryIO) -> bool:
        return self._read_file(peer, WATCHER_CHECKPOINT_FILE_NAME, target)

    @raise_unavailable("Could not save the rolling state to Drive.")
    def put_rolling_state(self, peer: str, source: BinaryIO) -> None:
        self._save_file(peer, WATCHER_ROLLING_STATE_FILE_NAME, source)

    @raise_unavailable("Could not read the rolling state from Drive.")
    def get_rolling_state(self, peer: str, target: BinaryIO) -> bool:
        return self._read_file(peer, WATCHER_ROLLING_STATE_FILE_NAME, target)

    @raise_unavailable("Could not remove the watcher state from Drive.")
    def reset(self, peer: str) -> None:
        peer_folder_id = self._peer_folder_id(peer)
        if peer_folder_id is not None:
            self._cached_client.delete_file(peer_folder_id)

    @raise_unavailable("Could not list the watcher state on Drive.")
    def peers_with_saved_state(self) -> list[str]:
        watcher_folder_id = self._watcher_folder_id()
        if watcher_folder_id is None:
            return []
        folder_filter = DriveFileFilter(parent_id=watcher_folder_id, is_folder=True)
        peer_folders = self._cached_client.search_files(folder_filter.as_drive_query())
        return [cast(str, f.name) for f in peer_folders]

    def _save_file(self, peer: str, name: str, source: BinaryIO) -> None:
        """Upload all of ``source`` as the file ``name`` of ``peer``, in chunks."""
        client = self._cached_client.client
        peer_folder_id = self._peer_folder_id(peer) or self._create_peer_folder(peer)
        payload = client.create_stream_payload(source)
        file_id = self._file_id(peer, name)
        if file_id is None:
            self._cached_client.create_file(name, peer_folder_id, payload)
        else:
            execute_with_retries(
                client.drive_service.files().update(fileId=file_id, media_body=payload)
            )

    def _read_file(self, peer: str, name: str, target: BinaryIO) -> bool:
        """Write the file ``name`` of ``peer`` to ``target``, in chunks. False
        if there is none."""
        file_id = self._file_id(peer, name)
        if file_id is None:
            return False
        self._cached_client.client.download_file_to(file_id, target)
        return True

    def _file_id(self, peer: str, name: str) -> str | None:
        """The id of the file ``name`` of ``peer``, or None if there is none."""
        peer_folder_id = self._peer_folder_id(peer)
        if peer_folder_id is None:
            return None
        return self._find_id(name, peer_folder_id)

    def _peer_folder_id(self, peer: str) -> str | None:
        """The id of the folder of ``peer``, or None if there is none."""
        watcher_folder_id = self._watcher_folder_id()
        if watcher_folder_id is None:
            return None
        return self._find_id(peer, watcher_folder_id)

    def _create_peer_folder(self, peer: str) -> str:
        watcher_folder_id = self._watcher_folder_id() or self._create_watcher_folder()
        return self._cached_client.create_folder(peer, watcher_folder_id)

    def _find_id(self, name: str, parent_id: str) -> str | None:
        """The id of the file or folder ``name`` in ``parent_id``, or None.

        Raises:
            RuntimeError: if the folder holds more than one of that name.
        """
        file_filter = DriveFileFilter(name=name, parent_id=parent_id)
        files = self._cached_client.find_files(file_filter)
        if len(files) > 1:
            raise RuntimeError(
                f"Found {len(files)} files named {name} in one folder of the "
                "watcher state on Drive. Exactly one is expected."
            )
        return files[0].file_id if files else None

    def _watcher_folder_name(self) -> str:
        return (
            f"{self._cached_client.email}-{SYFT_VERSION}{WATCHER_STATE_FOLDER_SUFFIX}"
        )

    def _watcher_folder_id(self) -> str | None:
        """The id of the watcher folder, or None if there is none yet."""
        return self._cached_client.find_versioned_folder_id(
            name_contains=(
                f"{self._cached_client.email}-",
                WATCHER_STATE_FOLDER_SUFFIX,
            ),
            current_version_folder_name=self._watcher_folder_name(),
        )

    def _create_watcher_folder(self) -> str:
        return self._cached_client.create_folder(
            self._watcher_folder_name(), self._cached_client.get_syftbox_folder_id()
        )

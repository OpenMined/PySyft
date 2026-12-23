"""Messages between peers on Google Drive: the inbox and outbox folders."""

import threading
import time
import warnings
from collections.abc import Container
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from syft.sync.connections.drive.gdrive_client import DRIVE_BATCH_SIZE, GDriveClient
from syft.sync.connections.drive.drive_cached_client import (
    DriveCachedClient,
    valid_events_from_file_metadatas,
)
from syft.sync.connections.drive.gdrive_retry import (
    DEFAULT_BACKOFF_MULTIPLIER,
    DEFAULT_INITIAL_DELAY,
    DEFAULT_MAX_RETRIES,
    batch_execute_with_retries,
    execute_with_retries,
    is_retryable_error,
    raise_unavailable,
)
from syft.sync.events.file_change_event import FileChangeEventsMessageFileName
from syft.sync.messages.proposed_filechange import FileNameParseError, MessageFileName
from syft.sync.connections.exceptions import ConnectionUnavailableError
from syft.sync.connections.protocols import OUTBOX_LOOKBACK_SECONDS, P2PConnection
from syft.sync.connections.types import MessageKind, RawMessage, SendStatus

# Threads that download the messages of one receive at the same time.
DOWNLOAD_WORKERS = 10


def _download_or_skip(
    client: GDriveClient,
    peer: str,
    kind: MessageKind,
    listed: dict,
    download_folder: Path | None,
) -> RawMessage | None:
    """One listed message file, downloaded to a file in ``download_folder``, or
    into memory without one. None with a warning when the file cannot be
    downloaded, for example because it was deleted.

    Raises:
        ConnectionUnavailableError: when Drive cannot be reached.
    """
    name = listed["file_name"]
    fields = {"sender": peer, "msg_id": name, "kind": kind, "handle": listed["file_id"]}
    try:
        with raise_unavailable(f"Drive is unreachable; message {name} waits"):
            if download_folder is None:
                return RawMessage(
                    data=client.download_file(listed["file_id"]), **fields
                )
            # The name was parsed from a message file name, so it is a plain
            # file name.
            data_file = download_folder / name
            with open(data_file, "wb") as target:
                client.download_file_to(listed["file_id"], target)
            return RawMessage(data_file=data_file, **fields)
    except ConnectionUnavailableError:
        raise
    except Exception as e:
        warnings.warn(f"Skipped message {name}: download failed: {e!r}")
        return None


def _before_first_failure(
    messages: list[RawMessage | None],
) -> list[RawMessage]:
    """``messages`` up to the first that failed to download."""
    end = messages.index(None) if None in messages else len(messages)
    return messages[:end]


def _valid_message_names(file_metadatas: list[dict]) -> list[MessageFileName]:
    res = []
    for file_metadata in file_metadatas:
        try:
            res.append(MessageFileName.from_string(file_metadata["name"]))
        except FileNameParseError:
            continue
    return res


class DriveP2PConnection(P2PConnection):
    """Messages through the shared inbox and outbox folders.

    A proposed change goes to the DO's inbox and file events go to the DS's
    outbox. ``msg_id`` is the file name. A written file is ``DELIVERED``: it
    waits in the folder until the peer reads it.

    Both are read through ``receive``, and a processed message of either kind
    is archived: the DS keeps what it received in its own storage. A message
    whose move failed stays in the outbox, so ``receive`` lists only the
    outbox messages from shortly before ``after`` on, leaving out the ones
    already received. The DO still compacts the messages waiting in its own
    outbox through the Drive-only methods below.
    """

    keeps_sent_messages = True

    def __init__(self, cached_client: DriveCachedClient):
        self._cached_client = cached_client

    def start(self) -> None:
        self._cached_client.start()

    def clone_for_thread(self) -> "DriveP2PConnection":
        """A connection over a new Drive client, for use from another thread."""
        return DriveP2PConnection(self._cached_client.clone_for_thread())

    def reset_caches(self) -> None:
        self._cached_client.reset_caches()

    def send(
        self, peer: str, msg_id: str, data: bytes, kind: MessageKind
    ) -> SendStatus:
        with raise_unavailable(f"Could not send message {msg_id} to Drive."):
            if kind is MessageKind.PROPOSED_CHANGES:
                self.watcher_send_raw_bytes_to_inbox(peer, msg_id, data)
            elif kind is MessageKind.FILE_EVENTS:
                self.owner_write_raw_bytes_to_outbox(peer, msg_id, data)
            else:
                raise ValueError(f"Drive has no folder for messages of kind {kind!r}")
        return SendStatus.DELIVERED

    def delivered(self) -> list[str]:
        # Every Drive send is DELIVERED when it returns; none waits for a peer.
        return []

    def receive(
        self,
        peer: str,
        kind: MessageKind,
        after: str | None = None,
        max_messages: int | None = None,
        already_received: Container[str] = frozenset(),
        download_folder: Path | None = None,
    ) -> list[RawMessage]:
        """One listing of the folder, then the files download in parallel, to
        files in ``download_folder`` when it is given.

        Proposed changes come from my inbox, and ``after`` is not needed there.
        File events come from ``peer``'s outbox, where a message whose move to
        the archive failed stays. Those from ``OUTBOX_LOOKBACK_SECONDS`` before
        ``after`` on are listed, and the ones in ``already_received`` are left
        out before downloading.

        A file that cannot be downloaded is left out with a warning. In the
        inbox it does not hold back the others. In the outbox it ends the list,
        because the reader passes the last message it got as ``after`` and
        would never get the missed one.

        Raises:
            ConnectionUnavailableError: when Drive cannot be reached. Every
                message stays in its folder.
        """
        if kind is MessageKind.PROPOSED_CHANGES:
            listed = self._list_inbox(peer)
        else:
            listed = self._list_outbox(peer, after, already_received)
        listed = listed[:max_messages]
        messages = self._download_all(peer, kind, listed, download_folder)
        if kind is MessageKind.FILE_EVENTS:
            messages = _before_first_failure(messages)
        return [m for m in messages if m is not None]

    def _download_all(
        self,
        peer: str,
        kind: MessageKind,
        listed: list[dict],
        download_folder: Path | None,
    ) -> list[RawMessage | None]:
        """Each listed file as a message, in order; None for a file that could
        not be downloaded. Several files download over a thread pool with one
        client copy per thread, because the Drive client is not thread-safe."""
        if len(listed) <= 1:
            return [
                _download_or_skip(
                    self._cached_client.client, peer, kind, m, download_folder
                )
                for m in listed
            ]
        per_thread = threading.local()

        def download(m: dict) -> RawMessage | None:
            if not hasattr(per_thread, "client"):
                per_thread.client = self._cached_client.client.clone_for_thread()
            return _download_or_skip(per_thread.client, peer, kind, m, download_folder)

        workers = min(DOWNLOAD_WORKERS, len(listed))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            return list(pool.map(download, listed))

    def mark_processed(self, message: RawMessage) -> None:
        execute_with_retries(self._archive_request(message))

    def mark_all_processed(self, messages: list[RawMessage]) -> None:
        """Archive every message, up to ``DRIVE_BATCH_SIZE`` moves per request.

        While a move fails with a transient error, the failed moves are tried
        again, up to ``DEFAULT_MAX_RETRIES`` times. A move that still fails is
        warned about, and its file stays in the folder it was read from.
        """
        move_errors = self._archive_messages_in_batches(messages)
        for attempt in range(DEFAULT_MAX_RETRIES):
            if not any(is_retryable_error(error) for error in move_errors.values()):
                break
            time.sleep(DEFAULT_INITIAL_DELAY * DEFAULT_BACKOFF_MULTIPLIER**attempt)
            unarchived_messages = [m for m in messages if m.handle in move_errors]
            move_errors = self._archive_messages_in_batches(unarchived_messages)
        for file_id, error in move_errors.items():
            warnings.warn(f"Could not archive message file {file_id}: {error!r}")

    def _archive_messages_in_batches(
        self, messages: list[RawMessage]
    ) -> dict[str, Exception]:
        """Move each of ``messages`` to its archive folder, up to
        ``DRIVE_BATCH_SIZE`` moves per request. Returns the error of each move
        that failed, by file id."""
        # file id -> error of its move
        move_errors: dict[str, Exception] = {}

        def callback(request_id, response, exception):
            if exception is not None:
                move_errors[request_id] = exception

        drive_service = self._cached_client.client.drive_service
        for i in range(0, len(messages), DRIVE_BATCH_SIZE):
            batch = drive_service.new_batch_http_request(callback=callback)
            for m in messages[i : i + DRIVE_BATCH_SIZE]:
                batch.add(self._archive_request(m), request_id=m.handle)
            batch_execute_with_retries(batch)
        return move_errors

    def fetch_message(self, handle: str) -> bytes:
        return self._cached_client.client.download_file(handle)

    def own_outbox_message_metadatas(self, peer: str) -> list[dict]:
        """The messages in my outbox to ``peer``, without downloading. An
        outbox whose folder is not found holds none."""
        folder_id = self._cached_client.get_own_datasite_outbox_id(peer)
        if folder_id is None:
            return []
        return self._cached_client.get_file_metadatas_from_folder(
            folder_id, since_timestamp=None
        )

    def delete_messages(self, handles: list[str]) -> None:
        self._cached_client.client.delete_multiple_files_by_ids(handles)

    # -- Drive -----------------------------------------------------------------

    def _list_inbox(self, peer: str) -> list[dict]:
        """The messages in the inbox from ``peer``, oldest first, each with
        ``file_id`` and ``file_name``, without downloading them."""
        inbox_folder_id = self._cached_client.get_own_datasite_inbox_id(peer)
        if inbox_folder_id is None:
            raise ValueError(f"Inbox folder for {peer} not found")
        file_metadatas = self._cached_client.get_file_metadatas_from_folder(
            inbox_folder_id
        )
        name_to_id = {f["name"]: f["id"] for f in file_metadatas}
        return [
            {"file_id": name_to_id[name.as_string()], "file_name": name.as_string()}
            for name in sorted(
                _valid_message_names(file_metadatas),
                key=lambda x: x.submitted_timestamp,
            )
        ]

    def _list_outbox(
        self, peer: str, after: str | None, already_received: Container[str]
    ) -> list[dict]:
        """The messages in ``peer``'s outbox to me from ``OUTBOX_LOOKBACK_SECONDS``
        before the message ``after`` on, without those in ``already_received``,
        oldest first, each with ``file_id`` and ``file_name``, without
        downloading them. An outbox whose folder is not found holds none.

        The look-back lists ``after`` and the messages just before it again,
        which the DS received in earlier syncs; ``already_received`` skips them."""
        folder_id = self._cached_client.get_peer_datasite_outbox_id(peer)
        if folder_id is None:
            return []
        since = None
        if after is not None:
            sent_at = FileChangeEventsMessageFileName.from_string(after).timestamp
            since = sent_at - OUTBOX_LOOKBACK_SECONDS
        file_metadatas = self._cached_client.get_file_metadatas_from_folder(
            folder_id, since_timestamp=since
        )
        name_to_id = {f["name"]: f["id"] for f in file_metadatas}
        names = sorted(
            valid_events_from_file_metadatas(file_metadatas), key=lambda x: x.timestamp
        )
        return [
            {"file_id": name_to_id[name.as_string()], "file_name": name.as_string()}
            for name in names
            if name.as_string() in name_to_id
            and name.as_string() not in already_received
        ]

    def _archive_request(self, message: RawMessage):
        """The request that moves ``message`` from the folder it was read from
        to its archive folder. That folder is the file's only parent and both
        folder ids are cached, so the move is one Drive call. The archive
        folder is named after ``message.sender``, which receive set from the
        folder it read, never from the message body."""
        return self._cached_client.client.drive_service.files().update(
            fileId=message.handle,
            addParents=self._cached_client.get_archive_folder_id(message.sender),
            removeParents=self._source_folder_id(message),
            fields="id",
            supportsAllDrives=True,
        )

    def _source_folder_id(self, message: RawMessage) -> str | None:
        """The folder ``message`` was read from: my inbox for proposed changes,
        the sender's outbox to me for file events."""
        if message.kind is MessageKind.PROPOSED_CHANGES:
            return self._cached_client.get_own_datasite_inbox_id(message.sender)
        return self._cached_client.get_peer_datasite_outbox_id(message.sender)

    def watcher_send_raw_bytes_to_inbox(
        self, recipient: str, filename: str, data: bytes
    ) -> None:
        inbox_id = self._cached_client.get_peer_datasite_inbox_id(recipient)
        if inbox_id is None:
            raise Exception(f"Inbox folder for {recipient}'s datasite not found")

        payload, _ = self._cached_client.client.create_file_payload(data)
        file_metadata = {"name": filename, "parents": [inbox_id]}

        result = self._cached_client.client.create_syft_file(
            file_metadata, payload, fields="id, parents"
        )

        file_id = result.get("id")
        actual_parents = result.get("parents", [])
        if inbox_id not in actual_parents:
            print(
                f"WARNING: Message file {file_id} was not placed in inbox folder "
                f"{inbox_id}. Actual parents: {actual_parents}. "
                f"Moving file to correct folder..."
            )
            execute_with_retries(
                self._cached_client.client.drive_service.files().update(
                    fileId=file_id,
                    addParents=inbox_id,
                    fields="id, parents",
                )
            )

    def owner_write_raw_bytes_to_outbox(
        self, recipient: str, filename: str, data: bytes
    ) -> None:
        outbox_folder_id = self._cached_client.get_own_datasite_outbox_id(recipient)
        if outbox_folder_id is None:
            raise ValueError(f"Outbox folder for {recipient} not found")

        file_payload, _ = self._cached_client.client.create_file_payload(data)
        file_metadata = {"name": filename, "parents": [outbox_folder_id]}

        result = self._cached_client.client.create_syft_file(
            file_metadata, file_payload, fields="id, parents"
        )

        file_id = result.get("id")
        actual_parents = result.get("parents", [])
        if outbox_folder_id not in actual_parents:
            print(
                f"WARNING: Event message {file_id} was not placed in outbox folder "
                f"{outbox_folder_id}. Actual parents: {actual_parents}. "
                f"Moving file to correct folder..."
            )
            execute_with_retries(
                self._cached_client.client.drive_service.files().update(
                    fileId=file_id,
                    addParents=outbox_folder_id,
                    fields="id, parents",
                )
            )

"""The send queue: the files a DS pushed and has not sent yet, in push order.

A dropped connection or a stopped kernel must not lose a job submission. Each
push to a peer is saved to
``<syftbox>/<me>/private/send_queue/<peer>/<entry_id>.json`` before any network
call. ``private/`` is never synced.

An entry holds the paths of one push, not their content. The upload reads each
file when it sends it, so it sends the content the file has at that time. One
entry is written in one step, so the queue holds a whole push or none of it. A
path leaves its entry once the peer has the file.

The upload puts the files of several pushes in one message, up to
``MAX_MESSAGE_SIZE``, and splits a bigger push over several messages.
"""

import time
from contextlib import AbstractContextManager
from pathlib import Path
from uuid import uuid4

from pydantic import BaseModel, ConfigDict

from syft.sync.peers.peer_store import PRIVATE_DIR_NAME
from syft.sync.sync.caches.persisted_dict import locked_file, write_text_atomic
from syft.sync.utils.versioned_file import read_versioned_json

SEND_QUEUE_DIR_NAME = "send_queue"
SEND_QUEUE_ENTRY_SUFFIX = ".json"
# Format of a send queue entry. Raise it when the layout of an entry changes. An
# entry of a later version is refused.
SEND_QUEUE_ENTRY_VERSION = 3
# The most file content, in bytes, that one message holds. A bigger file goes
# alone.
# max 50 MB
MAX_MESSAGE_SIZE = 50 * 1024 * 1024


def datasite_send_queue_path(syftbox_folder: Path | str, email: str) -> Path:
    """Per-datasite send queue: ``<syftbox_folder>/<email>/private/send_queue``."""
    return Path(syftbox_folder) / email / PRIVATE_DIR_NAME / SEND_QUEUE_DIR_NAME


def split_by_size(
    sized_paths: list[tuple[Path, int]], max_size: int
) -> list[list[Path]]:
    """Split ``sized_paths`` into groups, in order, of at most ``max_size``
    bytes. A path bigger than ``max_size`` is a group of its own."""
    groups: list[list[Path]] = []
    group: list[Path] = []
    group_size = 0
    for path, size in sized_paths:
        if group and group_size + size > max_size:
            groups.append(group)
            group, group_size = [], 0
        group.append(path)
        group_size += size
    if group:
        groups.append(group)
    return groups


class SendQueueEntry(BaseModel):
    """The paths of one push, in the datasite of the recipient."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    version: int
    paths: list[Path]

    @classmethod
    def read(cls, path: Path) -> "SendQueueEntry":
        """Read the entry at ``path``.

        Raises:
            ValueError: if a later client wrote the entry, or it has another
                shape.
        """
        return read_versioned_json(
            path, cls, SEND_QUEUE_ENTRY_VERSION, "send queue entry"
        )


class SendQueue:
    """The pushed paths of one DS, in one folder per recipient. An entry is a
    file named after the time of its push."""

    def __init__(self, folder: Path):
        self.folder = folder

    def add(self, recipient: str, paths: list[Path]) -> None:
        """Save a push of ``paths``, in the datasite of ``recipient``."""
        entry_id = f"{time.time_ns()}-{uuid4().hex}"
        self._write_entry(recipient, entry_id, list(dict.fromkeys(paths)))

    def recipients(self) -> list[str]:
        """The recipients that have a folder in the send queue."""
        if not self.folder.is_dir():
            return []
        return sorted(p.name for p in self.folder.iterdir() if p.is_dir())

    def entry_ids_in_datasite(self, recipient: str) -> list[str]:
        """The ids of the saved pushes to ``recipient``, oldest first."""
        entry_ids = [
            p.stem
            for p in self.recipient_folder(recipient).iterdir()
            if p.is_file() and p.suffix == SEND_QUEUE_ENTRY_SUFFIX
        ]
        return sorted(entry_ids, key=lambda e: int(e.split("-")[0]))

    def read_entry(self, recipient: str, entry_id: str) -> SendQueueEntry:
        """The saved push ``entry_id`` to ``recipient``.

        Raises:
            ValueError: if the entry is of a later version, or has another shape.
        """
        return SendQueueEntry.read(self._entry_path(recipient, entry_id))

    def paths(self, recipient: str, entry_ids: list[str]) -> list[Path]:
        """The paths in the entries ``entry_ids`` to ``recipient``, in push
        order, each once."""
        paths = [
            path
            for entry_id in entry_ids
            for path in self.read_entry(recipient, entry_id).paths
        ]
        return list(dict.fromkeys(paths))

    def remove_paths(
        self, recipient: str, entry_ids: list[str], paths: list[Path]
    ) -> None:
        """Remove ``paths`` from the entries ``entry_ids`` to ``recipient``. An
        entry with no path left is removed. A push saved after ``entry_ids``
        were listed keeps its paths, because its content is not sent yet."""
        for entry_id in entry_ids:
            entry_path = self._entry_path(recipient, entry_id)
            if not entry_path.is_file():
                continue
            entry_paths = self.read_entry(recipient, entry_id).paths
            remaining = [p for p in entry_paths if p not in paths]
            if not remaining:
                entry_path.unlink()
            elif len(remaining) < len(entry_paths):
                self._write_entry(recipient, entry_id, remaining)

    def locked(self) -> AbstractContextManager[None]:
        """A lock that one process at a time holds while it uploads."""
        return locked_file(self.folder)

    def recipient_folder(self, recipient: str) -> Path:
        return self.folder / recipient

    def _write_entry(self, recipient: str, entry_id: str, paths: list[Path]) -> None:
        entry = SendQueueEntry(version=SEND_QUEUE_ENTRY_VERSION, paths=paths)
        write_text_atomic(
            self._entry_path(recipient, entry_id), entry.model_dump_json()
        )

    def _entry_path(self, recipient: str, entry_id: str) -> Path:
        return self.recipient_folder(recipient) / f"{entry_id}{SEND_QUEUE_ENTRY_SUFFIX}"

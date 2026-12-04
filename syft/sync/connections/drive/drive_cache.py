"""The Drive folders and files that the Drive connections know, by id.

A lookup by name asks the cache first and searches Drive only when the cache
has no match. Drive's search costs an API call, and finds a file that another
account shared only minutes later.
"""

import threading
from dataclasses import dataclass, replace

from syft.sync.connections.drive.gdrive_client import GOOGLE_FOLDER_MIME_TYPE
from syft.sync.utils.syftbox_utils import lowercase_email

# The fields of a Drive file that DriveFileMetadata holds, for files().list.
FILE_METADATA_FIELDS = "id, name, mimeType, owners, parents"


@dataclass(frozen=True)
class DriveFileMetadata:
    """A folder or file on Drive. A removed one (deleted, trashed or no longer
    shared with me), as the changes feed shows it, has only its id."""

    file_id: str
    removed: bool
    name: str | None = None
    owner_email: str | None = None
    is_folder: bool = False
    # The folder it is in, when I can see that folder.
    parent_id: str | None = None

    @classmethod
    def from_drive_file(cls, file: dict) -> "DriveFileMetadata":
        """The metadata of a file resource of the Drive API, read with
        ``FILE_METADATA_FIELDS``."""
        parents = file.get("parents", [])
        return cls(
            file_id=file["id"],
            removed=False,
            name=file["name"],
            owner_email=single_owner_email(file),
            is_folder=file.get("mimeType") == GOOGLE_FOLDER_MIME_TYPE,
            parent_id=parents[0] if parents else None,
        )


def single_owner_email(file_metadata: dict) -> str | None:
    """The email of the one owner of a file, in lowercase, or None when it has
    none or several."""
    owners = file_metadata.get("owners", [])
    if len(owners) != 1 or "emailAddress" not in owners[0]:
        return None
    return lowercase_email(owners[0]["emailAddress"])


@dataclass(frozen=True)
class DriveFileFilter:
    """The folders and files a lookup wants. A field left at its default
    matches every file."""

    name: str | None = None
    name_contains: tuple[str, ...] = ()
    parent_id: str | None = None
    owner_email: str | None = None
    # Owned by a known account other than this one.
    excluded_owner_email: str | None = None
    is_folder: bool | None = None

    def matches(self, file: DriveFileMetadata) -> bool:
        name = file.name or ""
        checks = (
            self.name is None or name == self.name,
            all(part in name for part in self.name_contains),
            self.parent_id is None or file.parent_id == self.parent_id,
            self.owner_email is None or file.owner_email == self.owner_email,
            self.excluded_owner_email is None
            or file.owner_email not in (None, self.excluded_owner_email),
            self.is_folder is None or file.is_folder == self.is_folder,
        )
        return all(checks)

    def as_drive_query(self) -> str:
        """A Drive search for this filter, without trashed files.

        Drive's ``name contains`` matches word prefixes, and the query leaves
        out ``is_folder=False``, so filter the results with ``matches``.
        """
        clauses = ["trashed=false"]
        if self.name is not None:
            clauses.append(f"name='{self.name}'")
        clauses += [f"name contains '{part}'" for part in self.name_contains]
        if self.parent_id is not None:
            clauses.append(f"'{self.parent_id}' in parents")
        if self.owner_email is not None:
            clauses.append(f"'{self.owner_email}' in owners")
        if self.excluded_owner_email is not None:
            clauses.append(f"not '{self.excluded_owner_email}' in owners")
        if self.is_folder:
            clauses.append(f"mimeType='{GOOGLE_FOLDER_MIME_TYPE}'")
        return " and ".join(clauses)


class DriveCache:
    """The metadata of the Drive folders and files that a Drive client found,
    created or saw in the changes feed, by id. Message files are not stored.

    A client and its copies for other threads share one cache, so every
    method holds a lock.
    """

    def __init__(self) -> None:
        self._files: dict[str, DriveFileMetadata] = {}
        self._lock = threading.Lock()

    def add(self, file: DriveFileMetadata) -> None:
        """Store ``file``, in place of what was stored for its id."""
        with self._lock:
            self._files[file.file_id] = file

    def remove(self, file_ids: list[str]) -> None:
        """Drop ``file_ids`` and everything in them. An id that is not stored is
        ignored."""
        with self._lock:
            removed_ids = set(file_ids)
            while True:
                child_ids = {
                    f.file_id
                    for f in self._files.values()
                    if f.parent_id in removed_ids and f.file_id not in removed_ids
                }
                if not child_ids:
                    break
                removed_ids |= child_ids
            for removed_id in removed_ids:
                self._files.pop(removed_id, None)

    def rename(self, file_id: str, name: str) -> None:
        """Store the new ``name`` of ``file_id``. An id that is not stored is
        ignored."""
        with self._lock:
            file = self._files.get(file_id)
            if file is not None:
                self._files[file_id] = replace(file, name=name)

    def find(self, file_filter: DriveFileFilter) -> list[DriveFileMetadata]:
        """The stored folders and files that match ``file_filter``."""
        with self._lock:
            files = list(self._files.values())
        return [f for f in files if file_filter.matches(f)]

    def clear(self) -> None:
        with self._lock:
            self._files.clear()

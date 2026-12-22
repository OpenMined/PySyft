"""One Google Drive account, and where syft keeps its folders in it.

``DriveCachedClient`` logs in, finds and creates syft's folders, and keeps what
it finds in a ``DriveCache``. A folder whose name holds the client version
follows the version rules in this module.
"""

import re
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, cast

from google.oauth2.credentials import Credentials as GoogleCredentials
from googleapiclient.http import MediaIoBaseUpload
from pydantic import BaseModel, field_validator

from syft.sync.utils.syftbox_utils import lowercase_email
from syft.sync.connections.drive.gdrive_client import (
    GOOGLE_FOLDER_MIME_TYPE,
    SCOPES,
    GDriveClient,
    build_drive_service,
)
from syft.sync.connections.drive.drive_cache import (
    FILE_METADATA_FIELDS,
    DriveCache,
    DriveFileFilter,
    DriveFileMetadata,
)
from syft.sync.connections.drive.drive_changes_feed import DriveChangesFeedAPI
from syft.sync.connections.drive.gdrive_retry import execute_with_retries
from syft.sync.events.file_change_event import FileChangeEventsMessageFileName
from syft.sync.connections.naming import (
    is_message_file_name,
    timestamp_from_message_name,
)
from syft.sync.utils.syftbox_utils import check_env
from syft.sync.version.version_info import _parse_semver
from syft.version import SYFT_VERSION

if TYPE_CHECKING:
    from syft.sync.connections.drive.grdrive_config import GdriveConnectionConfig
    from syft.sync.connections.drive.mock_drive_service import MockDriveService

SYFTBOX_FOLDER = "SyftBox"
GDRIVE_P2P_FOLDER_DATASITE_PREFIX = "syft_datasite"


class GdriveArchiveFolder(BaseModel):
    sender_email: str
    recipient_email: str

    @field_validator("sender_email", "recipient_email")
    @classmethod
    def _lowercase_emails(cls, email: str) -> str:
        return lowercase_email(email)

    def as_string(self) -> str:
        return f"syft_{self.sender_email}_to_{self.recipient_email}_archive"


class GdrivePersonalSyftboxFolder(BaseModel):
    """Folder for personal SyftBox: {version}#{email} under /SyftBox/"""

    email: str

    @field_validator("email")
    @classmethod
    def _lowercase_email(cls, email: str) -> str:
        return lowercase_email(email)

    def as_string(self) -> str:
        return f"{SYFT_VERSION}#{self.email}"


# An email part of a folder name goes into Drive queries and local paths. It has
# one '@', a '.' in the domain, and no quote, slash, '#', whitespace or control
# character. It is not RFC 5322.
_EMAIL_PART = r"[^@\s'\"\\/#\x00-\x1f\x7f]+"
_FOLDER_EMAIL_RE = re.compile(rf"{_EMAIL_PART}@{_EMAIL_PART}\.{_EMAIL_PART}")


class GdriveP2PFolder(BaseModel):
    """Folder for peer communication: syft_datasite#version#datasite_email#inbox|outbox#peer_email"""

    datasite_email: str
    folder_type: str  # "inbox" or "outbox"
    peer_email: str

    @field_validator("datasite_email", "peer_email")
    @classmethod
    def _lowercase_emails(cls, email: str) -> str:
        return lowercase_email(email)

    @field_validator("datasite_email", "peer_email")
    @classmethod
    def _check_email(cls, v: str) -> str:
        if not _FOLDER_EMAIL_RE.fullmatch(v):
            raise ValueError(f"Invalid email in P2P folder name: {v!r}")
        return v

    def as_string(self) -> str:
        return f"{GDRIVE_P2P_FOLDER_DATASITE_PREFIX}#{SYFT_VERSION}#{self.datasite_email}#{self.folder_type}#{self.peer_email}"

    @classmethod
    def from_name(cls, name: str) -> "GdriveP2PFolder":
        parts = name.split("#")
        if len(parts) != 5 or parts[0] != GDRIVE_P2P_FOLDER_DATASITE_PREFIX:
            raise ValueError(f"Invalid P2P folder name: {name}")
        return cls(datasite_email=parts[2], folder_type=parts[3], peer_email=parts[4])


# Helpers for finding folders whose names embed SYFT_VERSION. Folder
# names use '#' or '-' as field separators with the version as one field,
# so we walk those fields looking for an X.Y.Z-shaped chunk -- no per-format
# parser needed. Patch-compat means same major.minor (matches the protocol
# definition in version_info.is_compatible_with).


def _looks_like_version(s: str) -> bool:
    """True if s is shaped like 'X.Y.Z' with all numeric parts."""
    parts = s.split(".")
    return len(parts) == 3 and all(p.isdigit() for p in parts)


def _extract_version_from_name(name: str) -> str | None:
    """Return the first '#'/'-'-separated field that looks like a semver."""
    for chunk in name.replace("-", "#").split("#"):
        if _looks_like_version(chunk):
            return chunk
    return None


def _is_any_version_of(name: str, current_version_folder_name: str) -> bool:
    """Whether ``name`` is ``current_version_folder_name`` with any version in it.

    The version is a whole '#'- or '-'-separated field, so an email that holds
    the same digits stays as it is.
    """
    version = _extract_version_from_name(name)
    if version is None:
        return False
    version_field = re.compile(rf"(^|[#-]){re.escape(version)}($|[#-])")
    name_for_this_version = version_field.sub(
        rf"\g<1>{SYFT_VERSION}\g<2>", name, count=1
    )
    return name_for_this_version == current_version_folder_name


# A folder id and name, with the version from the name. The version fields come
# first, so the default sort puts these in version order.
_VersionedFolder = tuple[int, int, int, str, str]


def _sorted_by_version(folders: list[tuple[str, str]]) -> list[tuple[str, str]]:
    """Folders from the lowest version to the highest.

    A name with no readable version sorts first, so a versioned folder always
    wins when the caller takes the last entry.
    """

    def key(entry: tuple[str, str]) -> tuple[int, int, int]:
        version_str = _extract_version_from_name(entry[1])
        if version_str is None:
            return (-1, -1, -1)
        try:
            return _parse_semver(version_str)
        except ValueError:
            return (-1, -1, -1)

    return sorted(folders, key=key)


def _partition_by_version(
    folders: list[tuple[str, str]],
    current_version: str | None = None,
) -> tuple[list[tuple[str, str]], list[tuple[str, str]], list[tuple[str, str]]]:
    """Split folders into (compatible, older, newer) by the version in the name.

    Compatible means the same major and minor as the current version. The function
    drops a folder that has no version in its name. Each list starts at the lowest
    version.
    """
    if current_version is None:
        current_version = SYFT_VERSION
    try:
        current = _parse_semver(current_version)
    except ValueError:
        return [], [], []

    compatible: list[_VersionedFolder] = []
    older: list[_VersionedFolder] = []
    newer: list[_VersionedFolder] = []
    for fid, name in folders:
        version_str = _extract_version_from_name(name)
        if version_str is None:
            continue
        try:
            found = _parse_semver(version_str)
        except ValueError:
            continue
        entry = (*found, fid, name)
        if found[:2] == current[:2]:
            compatible.append(entry)
        elif found < current:
            older.append(entry)
        else:
            newer.append(entry)

    def _ordered(entries: list[_VersionedFolder]) -> list[tuple[str, str]]:
        return [(fid, name) for *_, fid, name in sorted(entries)]

    return _ordered(compatible), _ordered(older), _ordered(newer)


def valid_events_from_file_metadatas(
    file_metadatas: list[dict],
) -> list[FileChangeEventsMessageFileName]:
    res = []
    for file_metadata in file_metadatas:
        fname = file_metadata["name"]
        try:
            message_filename = FileChangeEventsMessageFileName.from_string(fname)
        except ValueError:
            print(f"Warning: invalid event file name: {fname}")
            continue
        res.append(message_filename)
    return res


def _first_id(files: list[DriveFileMetadata]) -> str | None:
    """The id of the first of ``files``, or None when there are none."""
    return files[0].file_id if files else None


@dataclass
class DriveCachedClient:
    """The Drive client of one account, and where syft's folders are in it.

    It logs in, finds and creates syft's folders and files, and follows the
    version rules for a versioned folder name. What it finds, creates and sees
    in the changes feed goes into ``cache``, so a lookup by name costs no Drive
    call the second time. The router's connections share one.
    """

    client: GDriveClient
    email: str
    # Shared with the copies for other threads.
    cache: DriveCache = field(default_factory=DriveCache)
    # Shows what changed after its bookmark. None in a copy for another thread.
    changes_feed: DriveChangesFeedAPI | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        self.email = lowercase_email(self.email)

    @classmethod
    def from_config(cls, config: "GdriveConnectionConfig") -> "DriveCachedClient":
        return cls.from_token_path(
            config.email,
            config.token_path,
            bookmark_at_build=config.bookmark_at_build,
        )

    @classmethod
    def from_token_path(
        cls,
        email: str,
        token_path: Path | None,
        warm_syftbox_folder_id_cache: bool = True,
        bookmark_at_build: bool = True,
    ) -> "DriveCachedClient":
        """Log in with the OAuth token at ``token_path``, or with Colab's own
        login when ``token_path`` is None."""
        credentials = (
            GoogleCredentials.from_authorized_user_file(token_path, SCOPES)
            if token_path
            else None
        )
        new_service = partial(build_drive_service, credentials, environment=check_env())
        return cls._build(
            email, new_service, warm_syftbox_folder_id_cache, bookmark_at_build
        )

    @classmethod
    def from_service(
        cls,
        email: str,
        mock_service: "MockDriveService",
        warm_syftbox_folder_id_cache: bool = True,
        bookmark_at_build: bool = True,
    ) -> "DriveCachedClient":
        """A client for ``email`` over the backing store of ``mock_service``,
        for tests."""
        from syft.sync.connections.drive.mock_drive_service import (
            MockDriveService,
        )

        new_service = partial(MockDriveService, mock_service._backing_store, email)
        return cls._build(
            email, new_service, warm_syftbox_folder_id_cache, bookmark_at_build
        )

    @classmethod
    def _build(
        cls,
        email: str,
        new_service: Callable[[], Any],
        warm_syftbox_folder_id_cache: bool,
        bookmark_at_build: bool,
    ) -> "DriveCachedClient":
        """A client over a Drive service from ``new_service``, which also builds
        the service of each copy for another thread.

        Args:
            warm_syftbox_folder_id_cache: If True, eagerly resolve the personal
                SyftBox folder id (2-3 API calls). Pass False when the caller
                seeds the caches.
            bookmark_at_build: If True, take the changes feed's bookmark now (1
                API call). Pass False for a client that never loads peers; the
                feed then takes it at its first read.
        """
        cached_client = cls(GDriveClient(new_service(), new_service), email)
        cached_client.changes_feed = DriveChangesFeedAPI(cached_client.client)
        if bookmark_at_build:
            cached_client.changes_feed.take_bookmark()
        if warm_syftbox_folder_id_cache:
            cached_client.get_personal_syftbox_folder_id()
        return cached_client

    def clone_for_thread(self) -> "DriveCachedClient":
        """A copy over a new Drive client, for use from another thread, that
        shares this client's cache."""
        return DriveCachedClient(self.client.clone_for_thread(), self.email, self.cache)

    def reset_caches(self) -> None:
        self.cache.clear()

    # -- finding, creating and deleting ----------------------------------------

    def find_files(self, file_filter: DriveFileFilter) -> list[DriveFileMetadata]:
        """The folders and files that match ``file_filter``: from the cache,
        else with a Drive search.

        A match in the cache is trusted, so this is for a lookup by name. A
        listing searches Drive with ``search_files``, because the cache can
        miss files.
        """
        cached_files = self.cache.find(file_filter)
        if cached_files:
            return cached_files
        found_files = self.search_files(file_filter.as_drive_query())
        return [f for f in found_files if file_filter.matches(f)]

    def find_file_id(self, file_filter: DriveFileFilter) -> str | None:
        """The id of a folder or file that matches ``file_filter``, as
        ``find_files`` finds it, or None."""
        return _first_id(self.find_files(file_filter))

    def search_files(self, query: str) -> list[DriveFileMetadata]:
        """The folders and files that Drive's search finds for ``query``, from
        every result page. The cache stores them."""
        drive_files = self.client.list_all_files(query, fields=FILE_METADATA_FIELDS)
        found_files = [DriveFileMetadata.from_drive_file(f) for f in drive_files]
        for found_file in found_files:
            self.cache.add(found_file)
        return found_files

    def create_folder(self, name: str, parent_id: str) -> str:
        """Create my folder ``name`` in ``parent_id``. The cache stores it."""
        folder_id = self.client.create_folder(name, parent_id)
        self._cache_own_file(folder_id, name, parent_id, is_folder=True)
        return folder_id

    def create_file(self, name: str, parent_id: str, payload: MediaIoBaseUpload) -> str:
        """Create my file ``name`` in ``parent_id`` with the content
        ``payload``. The cache stores it."""
        body = {"name": name, "parents": [parent_id]}
        file_id = self.client.create_syft_file(body, payload)["id"]
        self._cache_own_file(file_id, name, parent_id, is_folder=False)
        return file_id

    def _cache_own_file(
        self, file_id: str, name: str, parent_id: str | None, is_folder: bool
    ) -> None:
        own_file = DriveFileMetadata(
            file_id=file_id,
            removed=False,
            name=name,
            owner_email=self.email,
            is_folder=is_folder,
            parent_id=parent_id,
        )
        self.cache.add(own_file)

    def rename_folder(self, folder_id: str, name: str) -> None:
        """Rename the folder ``folder_id`` on Drive and in the cache."""
        execute_with_retries(
            self.client.drive_service.files().update(
                fileId=folder_id, body={"name": name}
            )
        )
        self.cache.rename(folder_id, name)

    def delete_file(self, file_id: str) -> None:
        """Delete the folder or file ``file_id`` from Drive and the cache."""
        self.client.delete_file_by_id(file_id)
        self.cache.remove([file_id])

    def delete_files(self, file_ids: list[str]) -> None:
        """Delete the folders and files ``file_ids`` from Drive in batches, and
        from the cache. Ids that are gone or that another account owns are
        skipped."""
        self.client.delete_multiple_files_by_ids(file_ids)
        self.cache.remove(file_ids)

    # -- syft's folders --------------------------------------------------------

    def get_syftbox_folder_id(self) -> str:
        """/SyftBox"""
        return self.find_syftbox_folder_id() or self.create_syftbox_folder()

    def find_syftbox_folder_id(self) -> str | None:
        """The id of /SyftBox, or None when it does not exist yet."""
        syftbox_filter = DriveFileFilter(
            name=SYFTBOX_FOLDER, owner_email=self.email, is_folder=True
        )
        return self.find_file_id(syftbox_filter)

    def create_syftbox_folder(self) -> str:
        """Creates /SyftBox"""
        folder = self.client.create_syft_file(
            {"name": SYFTBOX_FOLDER, "mimeType": GOOGLE_FOLDER_MIME_TYPE}
        )
        self._cache_own_file(folder["id"], SYFTBOX_FOLDER, None, is_folder=True)
        return folder["id"]

    def get_personal_syftbox_folder_id(self) -> str:
        """/SyftBox/{version}#{email}"""
        return (
            self.find_personal_syftbox_folder_id()
            or self.create_personal_syftbox_folder()
        )

    def find_personal_syftbox_folder_id(self) -> str | None:
        return self.find_versioned_folder_id(
            name_contains=(f"#{self.email}",),
            current_version_folder_name=GdrivePersonalSyftboxFolder(
                email=self.email
            ).as_string(),
        )

    def create_personal_syftbox_folder(self) -> str:
        """Creates /SyftBox/{version}#{email}"""
        folder_name = GdrivePersonalSyftboxFolder(email=self.email).as_string()
        return self.create_folder(folder_name, self.get_syftbox_folder_id())

    def find_versioned_folder_id(
        self,
        name_contains: tuple[str, ...],
        current_version_folder_name: str,
    ) -> str | None:
        """The id of my folder in /SyftBox for this client version, or None.

        A folder for this version in the cache is trusted. Else Drive is
        searched for the folder of every version, and
        ``find_or_adopt_versioned_folder`` picks one, or renames the one of an
        earlier version. Only a name that is ``current_version_folder_name``
        with any version in it counts, because ``name_contains`` can match other
        folders too: '#{email}' also matches the P2P folders.

        Args:
            name_contains: Parts of the name of the folder, in every version.
            current_version_folder_name: The name of the folder for this client version.
        """
        folder_filter = DriveFileFilter(
            name_contains=name_contains,
            parent_id=self.get_syftbox_folder_id(),
            is_folder=True,
        )
        cached_folders = [
            (f.file_id, cast(str, f.name))
            for f in self.cache.find(folder_filter)
            if _is_any_version_of(cast(str, f.name), current_version_folder_name)
        ]
        compatible, _, _ = _partition_by_version(cached_folders)
        if compatible:
            return self.expect_one(compatible)
        found_folders = [
            (f.file_id, cast(str, f.name))
            for f in self.search_files(folder_filter.as_drive_query())
            if _is_any_version_of(cast(str, f.name), current_version_folder_name)
        ]
        return self.find_or_adopt_versioned_folder(
            found_folders, current_version_folder_name=current_version_folder_name
        )

    def find_or_adopt_versioned_folder(
        self,
        folders: list[tuple[str, str]],
        current_version_folder_name: str,
        current_version: str | None = None,
    ) -> str | None:
        """Return the id of a PRIVATE folder for this client version, or None.

        A private folder name holds the client version, so a minor upgrade looks
        for a name that does not exist yet. This method renames the folder of the
        highest earlier version to `current_version_folder_name` and keeps the
        data. A new folder would leave the data of the user on Drive and out of
        reach.

        Renames the folder, so the caller must own it and no peer may look it up by
        name. A P2P folder fails both conditions: use `expect_one` for those.

        Raises RuntimeError if only a folder from a later version exists, or if
        more than one compatible folder exists.
        """
        compatible, older, newer = _partition_by_version(folders, current_version)
        if compatible:
            return self.expect_one(compatible)
        if newer:
            names = [n for _, n in newer]
            latest = _extract_version_from_name(names[-1])
            raise RuntimeError(
                f"Found a folder from a later client version on Drive: {names}. "
                f"This client is {current_version or SYFT_VERSION} and "
                f"cannot read that data. Install syft {latest} or later."
            )
        if not older:
            return None

        folder_id, name = older[-1]
        # Only private folders are renamed, never P2P folders: peers find those by name.
        self.rename_folder(folder_id, current_version_folder_name)
        print(
            "Adopted the folder of an earlier version: "
            f"{name} -> {current_version_folder_name}"
        )
        if len(older) > 1:
            stale = [n for _, n in older[:-1]]
            print(
                f"Warning: {len(stale)} folder(s) of earlier versions stay on "
                f"Drive: {stale}"
            )
        return folder_id

    def expect_one(self, folders: list[tuple[str, str]]) -> str | None:
        """Return the single folder id, None if empty, raise if more than one.

        Auto-picking from multiple matches risks orphaning data, so the user
        must reconcile on Drive themselves.
        """
        if not folders:
            return None
        if len(folders) == 1:
            return folders[0][0]
        names = [n for _, n in folders]
        raise RuntimeError(
            f"Found {len(folders)} compatible folders on Drive: {names}. "
            f"Exactly one is expected. This usually indicates a stale folder "
            f"left behind by a prior client version. Please delete the stale "
            f"folder(s) on Drive (keeping the one with your data) and retry."
        )

    def create_peer_datasite_folder(self, peer_email: str, folder_type: str) -> str:
        """Create a datasite folder under /SyftBox for peer's datasite."""
        if folder_type not in ("inbox", "outbox"):
            raise ValueError(
                f"Invalid folder_type: {folder_type}. Must be 'inbox' or 'outbox'."
            )
        folder = GdriveP2PFolder(
            datasite_email=peer_email, folder_type=folder_type, peer_email=self.email
        )
        return self.create_folder(folder.as_string(), self.get_syftbox_folder_id())

    def delete_peer_datasite_folders(self, peer_email: str) -> None:
        """Delete my inbox and outbox folders for peer's datasite, with my files
        in them, from Drive and the cache. Drive moves the files of the peer
        there to the root of its My Drive."""
        folder_ids = [
            self.get_peer_datasite_inbox_id(peer_email),
            self.get_peer_datasite_outbox_id(peer_email),
        ]
        self.delete_files([fid for fid in folder_ids if fid is not None])

    def forget_own_datasite_folder_ids(self, peer_email: str) -> None:
        """Drop the folders peer made for my datasite from the cache, so the
        next lookup finds the folders peer makes next."""
        peer_folder_filter = DriveFileFilter(
            name_contains=(f"{GDRIVE_P2P_FOLDER_DATASITE_PREFIX}#", f"#{self.email}#"),
            owner_email=peer_email,
            is_folder=True,
        )
        self.cache.remove([f.file_id for f in self.cache.find(peer_folder_filter)])

    def find_p2p_folder_id(
        self,
        datasite_email: str,
        folder_type: str,
        peer_email: str,
        owner_email: str,
    ) -> str | None:
        """The id of the p2p folder with these emails and type, in any version:
        from the cache, else with a Drive search. With several versions, the
        highest."""

        # Drive's `name contains` is a fuzzy token/prefix match, not a substring
        # match, so it can return folders for other peers when email tokens
        # collide
        def _is_exact_match(name: str) -> bool:
            try:
                folder = GdriveP2PFolder.from_name(name)
            except ValueError:
                return False
            return (
                folder.datasite_email == datasite_email
                and folder.folder_type == folder_type
                and folder.peer_email == peer_email
            )

        folder_filter = DriveFileFilter(
            name_contains=(
                f"{GDRIVE_P2P_FOLDER_DATASITE_PREFIX}#",
                f"#{datasite_email}#{folder_type}#{peer_email}",
            ),
            owner_email=owner_email,
            is_folder=True,
        )
        folders = [
            (f.file_id, cast(str, f.name))
            for f in self.cache.find(folder_filter)
            if _is_exact_match(cast(str, f.name))
        ]
        if not folders:
            folders = [
                (f.file_id, cast(str, f.name))
                for f in self.search_files(folder_filter.as_drive_query())
                if _is_exact_match(cast(str, f.name))
            ]
        # Ignore the version in the name. Each peer builds this name from its own
        # client version, so a filter here hides the folder that the peer uses.
        # After an upgrade the client therefore finds the old folder and writes to
        # it. It makes no second folder, which an older peer would never look for.
        candidates = _sorted_by_version(folders)
        if not candidates:
            return None
        if len(candidates) > 1:
            print(
                f"Warning: {len(candidates)} P2P folders for {datasite_email} "
                f"{folder_type} {peer_email}; using {candidates[-1][1]}"
            )
        return candidates[-1][0]

    def get_peer_datasite_inbox_id(self, peer_email: str) -> str | None:
        """Get folder: syft_datasite_{peer}_inbox_{self}, owned by self."""
        return self.find_p2p_folder_id(
            datasite_email=peer_email,
            folder_type="inbox",
            peer_email=self.email,
            owner_email=self.email,
        )

    def get_peer_datasite_outbox_id(self, peer_email: str) -> str | None:
        """Get folder: syft_datasite_{peer}_outbox_{self}, owned by self."""
        return self.find_p2p_folder_id(
            datasite_email=peer_email,
            folder_type="outbox",
            peer_email=self.email,
            owner_email=self.email,
        )

    def get_own_datasite_inbox_id(self, peer_email: str) -> str | None:
        """Get folder: syft_datasite_{self}_inbox_{peer}, owned by peer."""
        return self.find_p2p_folder_id(
            datasite_email=self.email,
            folder_type="inbox",
            peer_email=peer_email,
            owner_email=peer_email,
        )

    def get_own_datasite_outbox_id(self, peer_email: str) -> str | None:
        """Get folder: syft_datasite_{self}_outbox_{peer}, owned by peer."""
        return self.find_p2p_folder_id(
            datasite_email=self.email,
            folder_type="outbox",
            peer_email=peer_email,
            owner_email=peer_email,
        )

    def get_archive_folder_id(self, sender_email: str) -> str:
        archive_folder_id = self.find_archive_folder_id(sender_email)
        if archive_folder_id is None:
            archive_folder_id = self.create_archive_folder(sender_email)
        return archive_folder_id

    def find_archive_folder_id(self, sender_email: str) -> str | None:
        """The id of my archive folder for ``sender_email``, or None."""
        archive_folder = GdriveArchiveFolder(
            sender_email=sender_email, recipient_email=self.email
        )
        archive_filter = DriveFileFilter(
            name=archive_folder.as_string(), owner_email=self.email, is_folder=True
        )
        return self.find_file_id(archive_filter)

    def create_archive_folder(self, sender_email: str) -> str:
        archive_folder = GdriveArchiveFolder(
            sender_email=sender_email, recipient_email=self.email
        )
        return self.create_folder(
            archive_folder.as_string(), self.get_syftbox_folder_id()
        )

    # -- what peers share ------------------------------------------------------

    def update_cache_from_changes_feed(self) -> None:
        """Read the changes feed, and update the cache with the folders and
        files that changed since the last read: store the new and changed
        ones, and drop the removed ones.

        Drive's search can take minutes to find a file that another account
        shares, so the lookups find it here first. Message files are left out,
        because they are found by listing their folder.

        Raises:
            RuntimeError: when the client has no changes feed, as in a copy for
                another thread.
        """
        if self.changes_feed is None:
            raise RuntimeError(
                "This Drive client has no changes feed. Only the client that the "
                "connections were built with has one."
            )
        changes = self.changes_feed.read_new_changes()
        for change in changes:
            if not change.removed and not is_message_file_name(cast(str, change.name)):
                self.cache.add(change)
        # A removed file has no name, so it is found by its id.
        self.cache.remove([change.file_id for change in changes if change.removed])

    def list_peer_folders(
        self, name_contains: tuple[str, ...]
    ) -> list[DriveFileMetadata]:
        """The folders that peers own and shared with me, whose name holds every
        part of ``name_contains``: from a Drive search and from the cache, with
        the same filter, once each.

        The changes feed puts a shared folder in the cache within seconds. The
        search also finds the folders shared before this client started.
        """
        folder_filter = DriveFileFilter(
            name_contains=name_contains,
            excluded_owner_email=self.email,
            is_folder=True,
        )
        searched_folders = [
            f
            for f in self.search_files(folder_filter.as_drive_query())
            if folder_filter.matches(f)
        ]
        cached_folders = self.cache.find(folder_filter)
        unique_folders = {f.file_id: f for f in searched_folders + cached_folders}
        return list(unique_folders.values())

    def get_file_metadatas_from_folder(
        self,
        folder_id: str,
        since_timestamp: float | None = None,
        page_size: int = 100,
    ) -> list[dict]:
        """
        Get file metadatas from folder with early termination.

        Args:
            folder_id: Google Drive folder ID
            since_timestamp: Optional timestamp. If provided, only files with a
                           newer timestamp are returned, and pagination stops at
                           a file from an earlier second.
            page_size: Number of files to fetch per API call. Default 100.

        Returns:
            List of file metadata dicts, sorted by name descending (newest first)
        """
        query = f"'{folder_id}' in parents and trashed=false"
        all_files = []
        page_token = None

        while True:
            results = execute_with_retries(
                self.client.drive_service.files().list(
                    q=query,
                    fields="files(id, name, size, mimeType, modifiedTime), nextPageToken",
                    pageSize=page_size,
                    pageToken=page_token,
                    orderBy="name desc",
                )
            )

            page_files = results.get("files", [])

            # Early termination: Check if this page contains old files
            if since_timestamp is not None and page_files:
                should_stop = False

                for file in page_files:
                    timestamp = timestamp_from_message_name(file["name"])

                    if timestamp is not None:
                        if timestamp > since_timestamp:
                            all_files.append(file)
                        elif int(timestamp) < int(since_timestamp):
                            # Drive sorts names as strings, so a 0.9 fraction of
                            # a second lists before 0.95. We stop when the
                            # second flips.
                            should_stop = True
                            break
                    else:
                        # No timestamp in filename, include the file
                        all_files.append(file)

                if should_stop:
                    # Don't fetch more pages
                    break
            else:
                # No early termination check, add all files
                all_files.extend(page_files)

            # Check for next page
            page_token = results.get("nextPageToken")
            if not page_token:
                break

        return all_files

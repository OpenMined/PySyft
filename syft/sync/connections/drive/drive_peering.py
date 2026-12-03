"""Finding and trusting peers on Google Drive.

The peer list is /SyftBox/SYFT_peers.json, the version document is
/SyftBox/SYFT_version.json, and the key bundles sit in a folder of their own.
A peer's files are looked up in the changes feed first, and else with a search.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any, Callable, Optional, cast

from pydantic import BaseModel
from syft_migration import MigrationError

from syft.sync.connections.drive.gdrive_client import GOOGLE_FOLDER_MIME_TYPE
from syft.sync.connections.drive.drive_cached_client import (
    GDRIVE_P2P_FOLDER_DATASITE_PREFIX,
    DriveCachedClient,
    GdriveP2PFolder,
)
from syft.sync.connections.drive.drive_changes_feed import (
    DriveFileChangeAPIResult,
    single_owner_email,
)
from syft.sync.connections.drive.gdrive_retry import (
    execute_with_retries,
    raise_unavailable,
)
from syft.sync.connections.naming import PEERS_META_KEY, SYFT_PEERS_VERSION
from syft.sync.connections.protocols import PeeringConnection
from syft.sync.version.exceptions import UnreadablePeerInfoError

if TYPE_CHECKING:
    from syft.sync.version.peer_info import PeerInfo


SYFT_PEERS_FILE = "SYFT_peers.json"

SYFT_VERSION_FILE = "SYFT_version.json"


class GdriveEncryptionBundlesFolder(BaseModel):
    """Folder for encryption bundles: syft_encryption_bundles#email"""

    email: str

    def as_string(self) -> str:
        return f"syft_encryption_bundles#{self.email}"


class DrivePeeringConnection(PeeringConnection):
    """Identity from the Google account; channels, the peer list, key bundles
    and version files in /SyftBox."""

    def __init__(self, cached_client: DriveCachedClient):
        self._cached_client = cached_client
        # Encryption bundles folder cache
        self._encryption_bundles_folder_id: str | None = None
        # SYFT_peers.json as loaded: peer email -> {"state", "public_encryption_bundle"},
        # plus "_meta" -> {"version"}. None until the first read.
        self._peers_json_cache: dict[str, dict[str, Any]] | None = None
        # What the changes feed showed, before Drive's search finds it:
        # peer email -> id of its SYFT_version.json,
        self._peer_info_file_ids: dict[str, str] = {}
        # peer email -> id of the key bundle it published for me.
        self._peer_bundle_file_ids: dict[str, str] = {}

    def clone_for_thread(self) -> "DrivePeeringConnection":
        """Peering over a new Drive client, for use from another thread, with
        these caches."""
        clone = DrivePeeringConnection(self._cached_client.clone_for_thread())
        clone._encryption_bundles_folder_id = self._encryption_bundles_folder_id
        clone._peers_json_cache = (
            dict(self._peers_json_cache) if self._peers_json_cache is not None else None
        )
        clone._peer_info_file_ids = dict(self._peer_info_file_ids)
        clone._peer_bundle_file_ids = dict(self._peer_bundle_file_ids)
        return clone

    def reset_caches(self) -> None:
        self._cached_client.reset_caches()
        self._encryption_bundles_folder_id = None
        self._peers_json_cache = None
        self._peer_info_file_ids.clear()
        self._peer_bundle_file_ids.clear()

    def whoami(self) -> str:
        """Return the email of the Google account behind the Drive service."""
        about = execute_with_retries(
            self._cached_client.client.drive_service.about().get(
                fields="user(emailAddress)"
            )
        )
        return about["user"]["emailAddress"]

    def open_channels(self, peer: str):
        """Create inbox + outbox folders for peer's datasite on own drive, share with peer.

        Creates:
        - syft_datasite_{peer}_inbox_{self} — I submit proposals to peer here
        - syft_datasite_{peer}_outbox_{self} — peer pushes events to me here
        """
        # Inbox: I write proposals, peer reads
        inbox_id = self._cached_client.get_peer_datasite_inbox_id(peer)
        if inbox_id is None:
            inbox_id = self._cached_client.create_peer_datasite_folder(peer, "inbox")
        self._cached_client.client.add_permission(inbox_id, peer, write=True)

        # Outbox: peer writes events, I read
        outbox_id = self._cached_client.get_peer_datasite_outbox_id(peer)
        if outbox_id is None:
            outbox_id = self._cached_client.create_peer_datasite_folder(peer, "outbox")
        self._cached_client.client.add_permission(outbox_id, peer, write=True)

    def _get_peers_file_id(self) -> str | None:
        """Find SYFT_peers.json file in /SyftBox folder"""
        syftbox_folder_id = self._cached_client.get_syftbox_folder_id()
        query = f"name='{SYFT_PEERS_FILE}' and '{syftbox_folder_id}' in parents and trashed=false"
        results = execute_with_retries(
            self._cached_client.client.drive_service.files().list(
                q=query, fields="files(id)"
            )
        )
        items = results.get("files", [])
        return items[0]["id"] if items else None

    def _download_peers_json(self) -> dict[str, dict[str, Any]]:
        """Fetch peers JSON from GDrive. Returns empty dict if not found.

        Maps each peer email to ``{"state": str, "public_encryption_bundle":
        dict}``, and ``_meta`` to ``{"version": int}``.

        Raises:
            ConnectionUnavailableError: when Drive cannot be reached.
            ValueError: when the file is not valid JSON.
        """
        with raise_unavailable("Could not read the peers file from Drive."):
            file_id = self._get_peers_file_id()
            if file_id is None:
                return {}
            file_data = self._cached_client.client.download_file(file_id)
        try:
            return json.loads(file_data.decode("utf-8"))
        except ValueError as e:
            raise ValueError(f"Could not read the peers file: {e}") from e

    def read_peer_registry(
        self, force_download: bool = False
    ) -> dict[str, dict[str, Any]]:
        """Return peers JSON, using the in-memory cache when available."""
        if self._peers_json_cache is not None and not force_download:
            return self._peers_json_cache
        self._peers_json_cache = self._download_peers_json()
        return self._peers_json_cache

    def _write_peers_json(self, peers_data: dict[str, dict[str, Any]]):
        """Write peers JSON to GDrive. Creates or updates the file."""
        peers_data = {
            **peers_data,
            PEERS_META_KEY: {"version": SYFT_PEERS_VERSION},
        }
        syftbox_folder_id = self._cached_client.get_syftbox_folder_id()
        file_id = self._get_peers_file_id()

        # Convert to JSON bytes
        json_data = json.dumps(peers_data, indent=2)
        file_payload, _ = self._cached_client.client.create_file_payload(json_data)

        if file_id is None:
            # Create new file
            file_metadata = {
                "name": SYFT_PEERS_FILE,
                "parents": [syftbox_folder_id],
            }
            result = self._cached_client.client.create_syft_file(
                file_metadata, file_payload
            )
            self._peers_json_cache = peers_data
            return result.get("id")
        else:
            # Update existing file
            execute_with_retries(
                self._cached_client.client.drive_service.files().update(
                    fileId=file_id, media_body=file_payload
                )
            )
            self._peers_json_cache = peers_data
            return file_id

    def update_peer_registry(
        self,
        peer: str,
        state: str,
        public_encryption_bundle: dict | None = None,
    ):
        """Update a single peer's state in the JSON file.

        Preserves existing fields when updating state.
        """
        peers_data = self.read_peer_registry()
        existing = peers_data.get(peer, {})
        existing["state"] = state
        if public_encryption_bundle is not None:
            existing["public_encryption_bundle"] = public_encryption_bundle
        peers_data[peer] = existing
        self._write_peers_json(peers_data)

    def incoming_peer_requests(self) -> list[str]:
        """Get list of pending peer requests.

        Scans for syft_datasite_#version#{self}_*  folders NOT owned by self — those are
        peers who created folders for our datasite — and adds the peers whose
        folder for our datasite is cached. Filters out already-accepted or
        rejected peers from SYFT_peers.json.
        """
        listed_folders = self._cached_client.client.list_all_files(
            f"name contains '{GDRIVE_P2P_FOLDER_DATASITE_PREFIX}#' "
            f"and name contains '#{self._cached_client.email}#' "
            f"and trashed=false "
            f"and mimeType = '{GOOGLE_FOLDER_MIME_TYPE}' "
            f"and not 'me' in owners",
            fields="id,name,owners",
        )
        peers_from_search = {
            GdriveP2PFolder.from_name(f["name"]).peer_email
            for f in listed_folders
            if self._is_own_inbox_outbox_folder(f["name"], single_owner_email(f))
        }
        # The changes feed caches a new folder before the search finds it.
        cached_peers = self._cached_client.peers_with_cached_own_datasite_folder()
        all_peers = peers_from_search | cached_peers

        peers_data = self.read_peer_registry()
        pending_peers = []
        for peer_email in all_peers:
            undecided = peers_data.get(peer_email, {}).get("state") not in [
                "accepted",
                "rejected",
            ]
            if undecided:
                pending_peers.append(peer_email)

        return pending_peers

    def _is_own_inbox_outbox_folder(self, name: str, owner_email: str | None) -> bool:
        """Whether the folder ``name``, owned by ``owner_email``, is an inbox or
        outbox folder that a peer made for my datasite.

        Any account can make a folder with such a name. A request is from the
        owner, so the name must name the owner.
        """
        try:
            folder = GdriveP2PFolder.from_name(name)
        except ValueError:
            # The query matches a name prefix, so a folder with another shape
            # can appear here.
            return False
        named_by_owner = (
            owner_email is not None
            and owner_email.casefold() == folder.peer_email.casefold()
        )
        return named_by_owner and folder.datasite_email == self._cached_client.email

    def warm_cache_new_peer_file_ids(self) -> None:
        """Read the changes feed, and cache the ids of the channels, version
        documents and key bundles that peers shared since the last read.

        Drive's search can take minutes to find a file that another account
        shares, so the lookups use these ids first.

        Raises:
            RuntimeError: when the client has no changes feed, as in a copy for
                another thread.
        """
        changes_feed = self._cached_client.changes_feed
        if changes_feed is None:
            raise RuntimeError(
                "This Drive client has no changes feed. Only the client that the "
                "connections were built with has one."
            )
        for change in changes_feed.read_new_changes():
            if change.removed:
                self._forget_peer_file_id(change.file_id)
            elif change.owner_email not in (None, self._cached_client.email):
                self._cache_file_id_from_change(change)

    def _cache_file_id_from_change(self, change: DriveFileChangeAPIResult) -> None:
        """Cache the id of ``change`` if it is a channel, version document or key
        bundle that its owner shared with me."""
        name = cast(str, change.name)
        owner_email = cast(str, change.owner_email)
        bundle_name = self._encryption_bundle_filename(
            owner_email, self._cached_client.email
        )
        is_file = not change.is_folder
        if change.is_folder and self._is_own_inbox_outbox_folder(name, owner_email):
            folder = GdriveP2PFolder.from_name(name)
            if folder.folder_type == "inbox":
                self._cached_client.cache_own_inbox_folder_id(
                    folder.peer_email, change.file_id
                )
            elif folder.folder_type == "outbox":
                self._cached_client.cache_own_outbox_folder_id(
                    folder.peer_email, change.file_id
                )
        elif is_file and name == SYFT_VERSION_FILE:
            self._peer_info_file_ids[owner_email] = change.file_id
        elif is_file and name == bundle_name:
            self._peer_bundle_file_ids[owner_email] = change.file_id

    def _forget_peer_file_id(self, file_id: str) -> None:
        """Forget ``file_id``, a file that was removed or trashed. Its change
        has no name, so it may be any of the cached files."""
        self._cached_client.forget_own_inbox_folder_id(file_id)
        self._cached_client.forget_own_outbox_folder_id(file_id)
        for peer_file_ids in (self._peer_info_file_ids, self._peer_bundle_file_ids):
            removed = [p for p, kept in peer_file_ids.items() if kept == file_id]
            for peer_email in removed:
                del peer_file_ids[peer_email]

    def _get_own_peer_info_file_id(self) -> Optional[str]:
        """Find the own peer info file, SYFT_version.json, in /SyftBox."""
        syftbox_folder_id = self._cached_client.get_syftbox_folder_id()
        query = f"name='{SYFT_VERSION_FILE}' and '{syftbox_folder_id}' in parents and trashed=false"
        results = execute_with_retries(
            self._cached_client.client.drive_service.files().list(
                q=query, fields="files(id)"
            )
        )
        items = results.get("files", [])
        return items[0]["id"] if items else None

    def publish_peer_info(self, peer_info: "PeerInfo") -> None:
        """Write the peer info file to /SyftBox. Creates or updates the file."""

        syftbox_folder_id = self._cached_client.get_syftbox_folder_id()
        file_id = self._get_own_peer_info_file_id()

        # Convert to JSON string
        json_data = peer_info.to_json()
        file_payload, _ = self._cached_client.client.create_file_payload(json_data)

        if file_id is None:
            # Create new file
            file_metadata = {
                "name": SYFT_VERSION_FILE,
                "parents": [syftbox_folder_id],
            }
            self._cached_client.client.create_syft_file(file_metadata, file_payload)
        else:
            # Update existing file
            execute_with_retries(
                self._cached_client.client.drive_service.files().update(
                    fileId=file_id, media_body=file_payload
                )
            )

    def _get_peer_info_file_id_of(self, peer_email: str) -> Optional[str]:
        """Find the peer info file, SYFT_version.json, of ``peer_email``: in the
        changes feed, else with a Drive search."""
        if peer_email in self._peer_info_file_ids:
            return self._peer_info_file_ids[peer_email]
        query = (
            f"name='{SYFT_VERSION_FILE}' and trashed=false and '{peer_email}' in owners"
        )
        results = execute_with_retries(
            self._cached_client.client.drive_service.files().list(
                q=query, fields="files(id)"
            )
        )
        items = results.get("files", [])
        return items[0]["id"] if items else None

    def read_own_peer_info(self) -> Optional["PeerInfo"]:
        """Read the own peer info file from /SyftBox.

        Returns None when there is no file.

        Raises:
            ConnectionUnavailableError: when Drive cannot be reached.
            UnreadablePeerInfoError: when the file is not a peer info file
                this client reads, such as one written by an unsupported release.
        """
        return self._read_peer_info_file(
            self._get_own_peer_info_file_id, "the own peer info file"
        )

    def read_peer_info(self, peer: str) -> Optional["PeerInfo"]:
        """Read the peer info file from a peer's /SyftBox folder.

        Returns None when the peer has no file that this account may read.

        Raises:
            ConnectionUnavailableError: when Drive cannot be reached.
            UnreadablePeerInfoError: when the file is not a peer info file
                this client reads, such as one written by an unsupported release.
        """
        return self._read_peer_info_file(
            lambda: self._get_peer_info_file_id_of(peer),
            f"the peer info file of {peer}",
        )

    def _read_peer_info_file(
        self, find_file_id: Callable[[], str | None], file_label: str
    ) -> Optional["PeerInfo"]:
        """Find, download and parse a peer info file.

        Returns None when ``find_file_id`` finds no file. ``file_label`` names
        the file in errors.
        """
        from syft.sync.version.peer_info import PeerInfo

        with raise_unavailable(f"Could not read {file_label} from Drive."):
            file_id = find_file_id()
            if file_id is None:
                return None
            file_data = self._cached_client.client.download_file(file_id)
        try:
            return PeerInfo.from_json(file_data.decode("utf-8"))
        except (ValueError, MigrationError) as e:
            raise UnreadablePeerInfoError(f"Could not read {file_label}: {e}") from e

    def grant_peer_info_read(self, peer: str, peer_info: "PeerInfo") -> None:
        """Share the peer info file with a peer so they can read it.

        A missing file is created from ``peer_info``, the info of this client.
        """
        file_id = self._get_own_peer_info_file_id()
        if file_id is None:
            self.publish_peer_info(peer_info)
            file_id = self._get_own_peer_info_file_id()

        if file_id:
            self._cached_client.client.add_permission(file_id, peer, write=False)

    def _find_encryption_bundles_folder_id(self) -> str | None:
        """The id of the encryption bundles folder of this user, or None when it does not exist."""
        if self._encryption_bundles_folder_id:
            return self._encryption_bundles_folder_id
        folder_name = GdriveEncryptionBundlesFolder(
            email=self._cached_client.email
        ).as_string()
        folder_id = self._cached_client.client.find_folder_by_name(
            folder_name, parent_id=self._cached_client.get_syftbox_folder_id()
        )
        if folder_id:
            self._encryption_bundles_folder_id = folder_id
        return folder_id

    def _get_or_create_encryption_bundles_folder_id(self) -> str:
        """Get or create the encryption bundles folder for this user."""
        folder_id = self._find_encryption_bundles_folder_id()
        if not folder_id:
            folder_name = GdriveEncryptionBundlesFolder(
                email=self._cached_client.email
            ).as_string()
            folder_id = self._cached_client.client.create_folder(
                folder_name, self._cached_client.get_syftbox_folder_id()
            )
            self._encryption_bundles_folder_id = folder_id
        return folder_id

    def _encryption_bundle_filename(self, owner_email: str, peer_email: str) -> str:
        return f"encryption_bundle_{owner_email}_for_{peer_email}.json"

    def publish_key_bundle(self, peer: str, bundle_json: str) -> None:
        """Write own encryption bundle for a peer to own bundles folder."""
        folder_id = self._get_or_create_encryption_bundles_folder_id()
        filename = self._encryption_bundle_filename(self._cached_client.email, peer)
        file_payload, _ = self._cached_client.client.create_file_payload(bundle_json)

        # Check if file already exists
        query = f"name='{filename}' and '{folder_id}' in parents and trashed=false"
        results = execute_with_retries(
            self._cached_client.client.drive_service.files().list(
                q=query, fields="files(id)"
            )
        )
        items = results.get("files", [])

        if items:
            execute_with_retries(
                self._cached_client.client.drive_service.files().update(
                    fileId=items[0]["id"], media_body=file_payload
                )
            )
        else:
            file_metadata = {"name": filename, "parents": [folder_id]}
            self._cached_client.client.create_syft_file(file_metadata, file_payload)

    def grant_key_bundle_read(self, peer: str) -> None:
        """Share the bundles folder with a peer so they can read bundles."""
        folder_id = self._get_or_create_encryption_bundles_folder_id()
        self._cached_client.client.add_permission(folder_id, peer, write=False)

    def read_own_key_bundle(self, peer: str) -> str | None:
        """Read the bundle this client published for ``peer``, or None.

        A read never creates the bundles folder: without it, nothing is published.
        """
        folder_id = self._find_encryption_bundles_folder_id()
        if folder_id is None:
            return None
        filename = self._encryption_bundle_filename(self._cached_client.email, peer)
        query = f"name='{filename}' and '{folder_id}' in parents and trashed=false"
        results = execute_with_retries(
            self._cached_client.client.drive_service.files().list(
                q=query, fields="files(id)"
            )
        )
        items = results.get("files", [])
        if not items:
            return None
        return self._cached_client.client.download_file(items[0]["id"]).decode("utf-8")

    def _find_peer_bundle_file_id(self, peer: str) -> str | None:
        """The id of the bundle ``peer`` wrote for me: from the changes feed,
        else with a Drive search. None when there is none."""
        if peer in self._peer_bundle_file_ids:
            return self._peer_bundle_file_ids[peer]
        filename = self._encryption_bundle_filename(peer, self._cached_client.email)
        query = f"name='{filename}' and trashed=false and '{peer}' in owners"
        results = execute_with_retries(
            self._cached_client.client.drive_service.files().list(
                q=query, fields="files(id)"
            )
        )
        items = results.get("files", [])
        return items[0]["id"] if items else None

    def read_peer_key_bundle(self, peer: str) -> str | None:
        """Read encryption bundle that peer wrote for us:
        encryption_bundle_{peer}_for_{self._cached_client.email}.json in peer's
        bundles folder.
        """
        bundle_file_id = self._find_peer_bundle_file_id(peer)
        if bundle_file_id is None:
            return None
        try:
            data = self._cached_client.client.download_file(bundle_file_id)
        except Exception as e:
            print(f"Warning: could not download the bundle of {peer}: {e}")
            return None
        try:
            return data.decode("utf-8")
        except ValueError as e:
            print(f"Warning: could not read the bundle of {peer}: {e}")
            return None

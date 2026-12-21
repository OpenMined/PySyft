"""Finding and trusting peers on Google Drive.

The peer list is /SyftBox/SYFT_peers.json, the version document is
/SyftBox/SYFT_version.json, and the key bundles sit in a folder of their own.
Every file is looked up in the Drive client's cache first, which the changes
feed fills, and else with a search.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any, Callable, Optional, cast

from pydantic import BaseModel, field_validator
from syft_migration import MigrationError

from syft.sync.utils.syftbox_utils import lowercase_email
from syft.sync.connections.drive.drive_cached_client import (
    GDRIVE_P2P_FOLDER_DATASITE_PREFIX,
    DriveCachedClient,
    GdriveP2PFolder,
)
from syft.sync.connections.drive.drive_cache import DriveFileFilter
from syft.sync.connections.drive.gdrive_retry import (
    execute_with_retries,
    raise_unavailable,
)
from syft.sync.connections.protocols import PeeringConnection
from syft.sync.peers.peer import PeerState
from syft.sync.peers.peer_registry_entry import (
    PeerRegistryEntry,
    load_peer_registry_entry,
)
from syft.sync.version.exceptions import UnreadablePeerInfoError

if TYPE_CHECKING:
    from syft.sync.version.peer_info import PeerInfo


SYFT_PEERS_FILE = "SYFT_peers.json"

SYFT_VERSION_FILE = "SYFT_version.json"


class GdriveEncryptionBundlesFolder(BaseModel):
    """Folder for encryption bundles: syft_encryption_bundles#email"""

    email: str

    @field_validator("email")
    @classmethod
    def _lowercase_email(cls, email: str) -> str:
        return lowercase_email(email)

    def as_string(self) -> str:
        return f"syft_encryption_bundles#{self.email}"


class DrivePeeringConnection(PeeringConnection):
    """Identity from the Google account; channels, the peer list, key bundles
    and version files in /SyftBox."""

    def __init__(self, cached_client: DriveCachedClient):
        self._cached_client = cached_client
        # SYFT_peers.json as loaded: peer email -> fields of its PeerRegistryEntry.
        # None until the first read.
        self._peers_json_cache: dict[str, dict[str, Any]] | None = None

    def clone_for_thread(self) -> "DrivePeeringConnection":
        """Peering over a new Drive client, for use from another thread, with
        these caches."""
        clone = DrivePeeringConnection(self._cached_client.clone_for_thread())
        clone._peers_json_cache = (
            dict(self._peers_json_cache) if self._peers_json_cache is not None else None
        )
        return clone

    def reset_caches(self) -> None:
        self._cached_client.reset_caches()
        self._peers_json_cache = None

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

    def close_channels(self, peer: str) -> None:
        """Delete my inbox and outbox folders for peer's datasite, and forget
        the ids of peer's folders for mine, which peer may have deleted."""
        self._cached_client.delete_peer_datasite_folders(peer)
        self._cached_client.forget_own_datasite_folder_ids(peer)

    def _get_peers_file_id(self) -> str | None:
        """Find SYFT_peers.json file in /SyftBox folder"""
        peers_file_filter = DriveFileFilter(
            name=SYFT_PEERS_FILE, parent_id=self._cached_client.get_syftbox_folder_id()
        )
        return self._cached_client.find_file_id(peers_file_filter)

    def _download_peers_json(self) -> dict[str, dict[str, Any]]:
        """Fetch peers JSON from GDrive. Returns empty dict if not found.

        Maps each peer email to the fields of its ``PeerRegistryEntry``. A file
        that syft 0.10.2 wrote also maps ``_meta`` to ``{"version": int}``.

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
        syftbox_folder_id = self._cached_client.get_syftbox_folder_id()
        file_id = self._get_peers_file_id()

        # Convert to JSON bytes
        json_data = json.dumps(peers_data, indent=2)
        file_payload, _ = self._cached_client.client.create_file_payload(json_data)

        if file_id is None:
            file_id = self._cached_client.create_file(
                SYFT_PEERS_FILE, syftbox_folder_id, file_payload
            )
            self._peers_json_cache = peers_data
            return file_id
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
        syftbox_id: str | None = None,
        force_download: bool = False,
    ):
        """Update a single peer's state in the JSON file.

        Preserves existing fields when updating state. ``force_download`` reads
        the file again first, so the write keeps what another process wrote.

        Raises:
            ValueError: when the entry of ``peer`` is not one this client
                reads, such as one a later client saved.
        """
        peers_data = self.read_peer_registry(force_download=force_download)
        entry_fields = peers_data.get(peer)
        if entry_fields is None:
            entry = PeerRegistryEntry(state=PeerState(state))
        else:
            entry = load_peer_registry_entry(entry_fields)
            entry.state = PeerState(state)
        if public_encryption_bundle is not None:
            entry.public_encryption_bundle = public_encryption_bundle
        if syftbox_id is not None:
            entry.syftbox_id = syftbox_id
        peers_data[peer] = entry.model_dump(mode="json")
        self._write_peers_json(peers_data)

    def record_syftbox_ids(self, syftbox_id_by_peer: dict[str, str]) -> None:
        """Record the SyftBox id of each peer, in one read and one write of the
        JSON file. The file is read again first, so the write keeps what
        another process wrote.

        Raises:
            ValueError: when the entry of a peer is not one this client reads.
        """
        peers_data = self.read_peer_registry(force_download=True)
        for peer, syftbox_id in syftbox_id_by_peer.items():
            # Another process may have removed the peer since this one loaded it.
            if peer not in peers_data:
                continue
            entry = load_peer_registry_entry(peers_data[peer])
            entry.syftbox_id = syftbox_id
            peers_data[peer] = entry.model_dump(mode="json")
        self._write_peers_json(peers_data)

    def remove_from_peer_registry(self, peer: str) -> None:
        """Delete the entry of ``peer`` from the JSON file. The file is read
        again first, so the write keeps what another process wrote."""
        peers_data = self.read_peer_registry(force_download=True)
        peers_data.pop(peer, None)
        self._write_peers_json(peers_data)

    def peers_with_channels_to_me(self) -> set[str]:
        """Get the peers who created folders for our datasite.

        Lists the syft_datasite#version#{self}#... folders that peers own. A
        peer's folders count only when the peer owns them.
        """
        peer_folders = self._cached_client.list_peer_folders(
            (f"{GDRIVE_P2P_FOLDER_DATASITE_PREFIX}#", f"#{self._cached_client.email}#")
        )
        return {
            GdriveP2PFolder.from_name(cast(str, f.name)).peer_email
            for f in peer_folders
            if self._is_own_inbox_outbox_folder(cast(str, f.name), f.owner_email)
        }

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
        named_by_owner = owner_email == folder.peer_email
        return named_by_owner and folder.datasite_email == self._cached_client.email

    def update_cache_from_changes_feed(self) -> None:
        """Update the Drive client's cache with the folders and files that
        changed since the last call, so the lookups find them at once."""
        self._cached_client.update_cache_from_changes_feed()

    def _get_own_peer_info_file_id(self) -> Optional[str]:
        """Find the own peer info file, SYFT_version.json, in /SyftBox."""
        version_file_filter = DriveFileFilter(
            name=SYFT_VERSION_FILE,
            parent_id=self._cached_client.get_syftbox_folder_id(),
        )
        return self._cached_client.find_file_id(version_file_filter)

    def publish_peer_info(self, peer_info: "PeerInfo") -> None:
        """Write the peer info file to /SyftBox. Creates or updates the file."""

        syftbox_folder_id = self._cached_client.get_syftbox_folder_id()
        file_id = self._get_own_peer_info_file_id()

        # Convert to JSON string
        json_data = peer_info.to_json()
        file_payload, _ = self._cached_client.client.create_file_payload(json_data)

        if file_id is None:
            self._cached_client.create_file(
                SYFT_VERSION_FILE, syftbox_folder_id, file_payload
            )
        else:
            # Update existing file
            execute_with_retries(
                self._cached_client.client.drive_service.files().update(
                    fileId=file_id, media_body=file_payload
                )
            )

    def _get_peer_info_file_id_of(self, peer_email: str) -> Optional[str]:
        """Find the peer info file, SYFT_version.json, of ``peer_email``."""
        version_file_filter = DriveFileFilter(
            name=SYFT_VERSION_FILE, owner_email=peer_email, is_folder=False
        )
        return self._cached_client.find_file_id(version_file_filter)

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
        folder_name = GdriveEncryptionBundlesFolder(
            email=self._cached_client.email
        ).as_string()
        folder_filter = DriveFileFilter(
            name=folder_name,
            parent_id=self._cached_client.get_syftbox_folder_id(),
            is_folder=True,
        )
        return self._cached_client.find_file_id(folder_filter)

    def _get_or_create_encryption_bundles_folder_id(self) -> str:
        """Get or create the encryption bundles folder for this user."""
        folder_id = self._find_encryption_bundles_folder_id()
        if folder_id is None:
            folder_name = GdriveEncryptionBundlesFolder(
                email=self._cached_client.email
            ).as_string()
            folder_id = self._cached_client.create_folder(
                folder_name, self._cached_client.get_syftbox_folder_id()
            )
        return folder_id

    def _encryption_bundle_filename(self, owner_email: str, peer_email: str) -> str:
        return f"encryption_bundle_{owner_email}_for_{peer_email}.json"

    def publish_key_bundle(self, peer: str, bundle_json: str) -> None:
        """Write own encryption bundle for a peer to own bundles folder."""
        folder_id = self._get_or_create_encryption_bundles_folder_id()
        filename = self._encryption_bundle_filename(self._cached_client.email, peer)
        file_payload, _ = self._cached_client.client.create_file_payload(bundle_json)

        bundle_file_id = self._cached_client.find_file_id(
            DriveFileFilter(name=filename, parent_id=folder_id)
        )
        if bundle_file_id is None:
            self._cached_client.create_file(filename, folder_id, file_payload)
        else:
            execute_with_retries(
                self._cached_client.client.drive_service.files().update(
                    fileId=bundle_file_id, media_body=file_payload
                )
            )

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
        bundle_file_id = self._cached_client.find_file_id(
            DriveFileFilter(name=filename, parent_id=folder_id)
        )
        if bundle_file_id is None:
            return None
        return self._cached_client.client.download_file(bundle_file_id).decode("utf-8")

    def _find_peer_bundle_file_id(self, peer: str) -> str | None:
        """The id of the bundle ``peer`` wrote for me, or None."""
        filename = self._encryption_bundle_filename(peer, self._cached_client.email)
        bundle_file_filter = DriveFileFilter(
            name=filename, owner_email=peer, is_folder=False
        )
        return self._cached_client.find_file_id(bundle_file_filter)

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

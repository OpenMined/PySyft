import io
import logging
import tempfile
import warnings
from collections.abc import Callable, Container, Iterator
from pathlib import Path
from typing import TYPE_CHECKING, BinaryIO, List, Optional

from pydantic import BaseModel
from syft_migration import MigratableObject, protocol_version_at_least

from syft.migrations import (
    EVENTS_CONTENT_FILES_PROTOCOL_VERSION,
    PROTOCOL_NAME,
    SYFT_CLIENT_PROTOCOL_VERSION,
    client_migration_service,
    client_registry,
)
from syft.sync.checkpoints.checkpoint import Checkpoint, IncrementalCheckpoint
from syft.sync.checkpoints.rolling_state import RollingState
from syft.sync.connections.base_connection import FileCollection
from syft.sync.connections.naming import PEERS_META_KEY
from syft.sync.connections.protocols import Connections
from syft.sync.connections.types import MessageKind, RawMessage, SendStatus
from syft.sync.events.file_change_event import (
    FileChangeEventsMessage,
    StoredFileChangeEvent,
)
from syft.sync.messages.proposed_filechange import ProposedFileChangesMessage
from syft.sync.peers.exceptions import SyftPeerNotReadyError
from syft.sync.peers.peer import Peer, PeerState
from syft.sync.peers.peer_store import PeerStore
from syft.sync.sync.caches.checkpoint_state_folder import CheckpointStateFolder
from syft.sync.utils.print_utils import (
    print_peer_added_to_platform,
    print_peer_adding_to_platform,
)

if TYPE_CHECKING:
    from syft.sync.version.peer_info import PeerInfo


logger = logging.getLogger(__name__)

# The temporary file that holds a checkpoint or rolling state archive in its
# encrypted form.
ENCRYPTED_ARCHIVE_FILE_NAME = "encrypted_archive"


class ConnectionRouter(BaseModel):
    """The one router of a manager. ``SyftboxManager.from_config`` builds it
    and hands it to every part, so they share one set of connections and one
    peer store."""

    # Built once with the router and never replaced. A test may swap in a
    # connection that does not use Google Drive, such as a fake p2p.
    connections: Connections

    peer_store: PeerStore

    def get_authenticated_email(self) -> str:
        return self.connections.peering_con.whoami()

    # =========================================================================
    # PROTOCOL NEGOTIATION
    # =========================================================================

    def negotiated_protocol_version_for_peer(self, peer_email: str) -> str | None:
        """The syft protocol version this client and ``peer_email`` both speak,
        or None when the peer's schema is not known.

        Raises:
            MigrationError: when no version satisfies both sides.
        """
        schema = self.peer_store.protocol_schema(peer_email, PROTOCOL_NAME)
        if schema is None:
            return None
        return client_registry.infer_protocol_version_to_use(schema)

    def pair_speaks_protocol(self, peer_email: str, version: str) -> bool:
        """Whether this client and ``peer_email`` both speak syft protocol
        ``version`` or later. False when the peer's schema is not known.

        Gate the behaviour that a protocol version adds on this check. Each side
        decides from the version file it read last, so one side can switch
        before the other. The new behaviour must still work while the peer uses
        the old one.

        Raises:
            MigrationError: when no version satisfies both sides.
        """
        negotiated = self.negotiated_protocol_version_for_peer(peer_email)
        return negotiated is not None and protocol_version_at_least(negotiated, version)

    # =========================================================================
    # MESSAGE SEND/RECEIVE (with encryption)
    # =========================================================================

    def _downgrade_for_peer(
        self, message: MigratableObject, peer_email: str
    ) -> MigratableObject:
        """Downgrade an outgoing message to the protocol the peer reads.

        The receive paths upgrade every blob on read, so this is the other
        half of the contract: both sides speak the lower of the two protocol
        versions, bounded by both floors. Migrations return new objects, so
        the caller's message is never mutated (one instance fans out to many
        recipients).

        A peer without a known schema is assumed to run the current protocol,
        the same policy as jobs; the assumption is logged.
        """
        schema = self.peer_store.protocol_schema(peer_email, PROTOCOL_NAME)
        if schema is None:
            logger.warning(
                f"No syft protocol schema known for peer {peer_email!r}. "
                f"This client writes protocol {SYFT_CLIENT_PROTOCOL_VERSION}. A "
                "peer that speaks an earlier protocol cannot read this message."
            )
            return message
        protocol_version = client_registry.infer_protocol_version_to_use(schema)
        if schema.version == protocol_version:
            # The peer speaks the negotiated version, so its advertised slim
            # schema is the target; computing our own full schema on every
            # send would rebuild every object's JSON schema for nothing.
            target = schema
        else:
            target = client_registry.schema_for_protocol_version(protocol_version)
        return client_migration_service.migrate_to_schema(message, target)

    def watcher_send_proposed_file_changes_message(
        self, recipient: str, proposed_file_changes_message: ProposedFileChangesMessage
    ):
        proposed_file_changes_message = self._downgrade_for_peer(
            proposed_file_changes_message, recipient
        )
        data = proposed_file_changes_message.as_compressed_data()
        data = self.peer_store.encrypt_if_needed(recipient, data)
        filename = proposed_file_changes_message.message_filename.as_string()
        self.connections.p2p_con.send(
            recipient, filename, data, MessageKind.PROPOSED_CHANGES
        )

    def owner_receive_proposed_messages(
        self, sender_email: str
    ) -> list[tuple[RawMessage, ProposedFileChangesMessage]]:
        """Every readable proposal waiting from ``sender_email``, oldest first,
        as received and as read. Pass the received ones to
        ``mark_all_processed`` once they are handled.

        A message that cannot be read (wrong format for the pair, bad
        signature, cannot be decrypted or decoded) is marked processed unread,
        with a warning, so it does not hold back the others.

        Raises:
            SyftPeerNotReadyError: when the peer is not set up yet. Every
                message stays unprocessed.
        """
        received = self.connections.p2p_con.receive(
            sender_email, MessageKind.PROPOSED_CHANGES
        )
        readable = []
        for raw in received:
            if (message := self._read_proposed_message(raw)) is not None:
                readable.append((raw, message))
        return readable

    def _read_proposed_message(
        self, raw: RawMessage
    ) -> ProposedFileChangesMessage | None:
        """``raw`` verified, decrypted and decoded, or None when it cannot be
        read; that message is then marked processed with a warning."""
        try:
            decrypted = self.peer_store.decrypt_and_verify_if_needed(
                raw.sender, raw.data
            )
            return ProposedFileChangesMessage.from_compressed_data(decrypted)
        except SyftPeerNotReadyError:
            raise
        except Exception as e:
            warnings.warn(f"Archived message {raw.msg_id} unread: {e!r}")
            self.connections.p2p_con.mark_processed(raw)
            return None

    def mark_all_processed(self, messages: list[RawMessage]) -> None:
        """Finish ``messages``, as received by either role."""
        self.connections.p2p_con.mark_all_processed(messages)

    def owner_write_event_messages_to_outbox(
        self, recipient_email: str, events_message: FileChangeEventsMessage
    ) -> SendStatus:
        events_message = self._downgrade_for_peer(events_message, recipient_email)
        data = self._serialize_events_message_for_peer(events_message, recipient_email)
        data = self.peer_store.encrypt_if_needed(recipient_email, data)
        fname = events_message.message_filepath.as_string()
        return self.connections.p2p_con.send(
            recipient_email, fname, data, MessageKind.FILE_EVENTS
        )

    def _serialize_events_message_for_peer(
        self, events_message: FileChangeEventsMessage, recipient_email: str
    ) -> bytes:
        """``events_message`` as the protocol of the pair sends it. A peer
        whose protocol is not known yet gets the protocol 0 layout, which
        every release reads."""
        if self.pair_speaks_protocol(
            recipient_email, EVENTS_CONTENT_FILES_PROTOCOL_VERSION
        ):
            return events_message.as_content_archive()
        return events_message.as_compressed_data()

    def watcher_receive_events_messages(
        self,
        sender_email: str,
        checkpoint_state_folder: CheckpointStateFolder,
        after: str | None = None,
        already_received: Container[str] = frozenset(),
        download_folder: Path | None = None,
    ) -> Iterator[tuple[RawMessage, list[StoredFileChangeEvent] | None]]:
        """The events messages from ``sender_email`` after the message
        ``after``, and any that landed after it, without those in
        ``already_received``, oldest first, as received and with their events.
        Pass the received ones to ``mark_all_processed`` once they are applied.

        They all download first: to files in ``download_folder`` when it is
        given, otherwise into memory. Each is read only when the iteration
        reaches it, so one message is in memory at a time. The content of its
        changes goes to ``checkpoint_state_folder``, and its events hold none
        of it.

        A message that can never be read (wrong format for the pair, bad
        signature, cannot be decrypted or decoded) comes with None and a
        warning, so the caller moves past it. The messages end, with a warning,
        at a message that cannot be read yet because the peer is not set up;
        it comes again at the next receive.
        """
        received = self.connections.p2p_con.receive(
            sender_email,
            MessageKind.FILE_EVENTS,
            after=after,
            already_received=already_received,
            download_folder=download_folder,
        )
        for raw in received:
            try:
                events = self._read_events_message(raw, checkpoint_state_folder)
            except SyftPeerNotReadyError as e:
                warnings.warn(f"Outbox messages of {sender_email} wait: {e}")
                return
            yield raw, events

    def _read_events_message(
        self, raw: RawMessage, checkpoint_state_folder: CheckpointStateFolder
    ) -> list[StoredFileChangeEvent] | None:
        """The events of ``raw``, verified, decrypted and decoded, with their
        content in ``checkpoint_state_folder``; or None with a warning when
        ``raw`` can never be read.

        Raises:
            SyftPeerNotReadyError: when the peer is not set up yet.
            OSError: when this client cannot read or write its own files, such
                as on a full disk. The message stays for the next receive.
        """
        try:
            data = self.peer_store.decrypt_and_verify_if_needed(raw.sender, raw.data)
            return FileChangeEventsMessage.read_stored_events(
                io.BytesIO(data), checkpoint_state_folder
            )
        except (SyftPeerNotReadyError, OSError):
            raise
        except Exception as e:
            warnings.warn(f"Skipped unreadable outbox message {raw.msg_id}: {e!r}")
            return None

    def download_outbox_message(self, file_id: str) -> bytes:
        """Download one message of my own outbox by its handle (thread-safe)."""
        return self.connections.p2p_con.clone_for_thread().fetch_message(file_id)

    def owner_get_outbox_file_metadatas(self, recipient_email: str) -> List[dict]:
        """The messages in my outbox to ``recipient_email``, without downloading."""
        return self.connections.p2p_con.own_outbox_message_metadatas(recipient_email)

    def owner_delete_outbox_messages(self, file_ids: List[str]) -> None:
        self.connections.p2p_con.delete_messages(file_ids)

    # =========================================================================
    # EVENT LOG (self-encrypted at rest when encryption enabled)
    # =========================================================================

    def owner_write_events_message_to_syftbox(
        self, events_message: FileChangeEventsMessage
    ):
        data = events_message.as_compressed_data()
        data = self.peer_store.encrypt_for_self_if_needed(data)
        filename = events_message.message_filepath.as_string()
        self.connections.owner_store_con.append_event(filename, data)

    def download_events_message_by_id(
        self, events_message_id: str
    ) -> FileChangeEventsMessage:
        """Download and decrypt a single events message (thread-safe)."""
        raw = self.connections.owner_store_con.clone_for_thread().fetch(
            events_message_id
        )
        raw = self.peer_store.decrypt_and_verify_for_self_if_needed(raw)
        return FileChangeEventsMessage.from_compressed_data(raw)

    # =========================================================================
    # PEER MANAGEMENT
    # =========================================================================

    def add_peer(self, peer_email: str, verbose: bool = True) -> Peer:
        platform = self.connections.platform

        if verbose:
            print_peer_adding_to_platform(peer_email, platform.module_path)

        self.connections.peering_con.open_channels(peer_email)

        if verbose:
            print_peer_added_to_platform(peer_email, platform.module_path)
        return Peer(email=peer_email, platforms=[platform])

    def get_all_peers_from_json(self, force_download: bool = False) -> List[Peer]:
        """Get all peers from SYFT_peers.json with their stored state."""
        peers_data = self.connections.peering_con.read_peer_registry(
            force_download=force_download
        )
        peers = []
        for email, data in peers_data.items():
            if email == PEERS_META_KEY:
                continue
            try:
                state = PeerState(data.get("state", "unknown"))
            except ValueError:
                # A later client wrote a state that this client does not know.
                # The writer changes one entry and keeps the rest, so the entry
                # stays in the file. The peer returns after an upgrade.
                logger.warning(
                    f"Skipping peer {email}: unknown state "
                    f"{data.get('state')!r}. Install a newer syft to see "
                    "this peer."
                )
                continue
            peer = Peer(
                email=email,
                platforms=[self.connections.platform],
                state=state,
                public_encryption_bundle=data.get("public_encryption_bundle"),
            )
            peers.append(peer)
        return peers

    def update_cache_from_changes_feed(self) -> None:
        """Cache the folders and files that changed since the last call, so the
        lookups of peer files and datasets find them at once."""
        self.connections.peering_con.update_cache_from_changes_feed()

    def get_peer_requests(self) -> List[Peer]:
        """Get pending peer requests"""
        peer_emails = self.connections.peering_con.incoming_peer_requests()
        return [
            Peer(
                email=peer_email,
                platforms=[self.connections.platform],
                state=PeerState.REQUESTED_BY_PEER,
            )
            for peer_email in peer_emails
        ]

    def update_peer_state(
        self,
        peer_email: str,
        state: str,
        public_encryption_bundle: dict | None = None,
    ):
        """Update peer state in storage"""
        self.connections.peering_con.update_peer_registry(
            peer_email, state, public_encryption_bundle
        )

    # =========================================================================
    # ENCRYPTION BUNDLE EXCHANGE
    # =========================================================================

    def write_encryption_bundle(self, peer_email: str, bundle_json: str) -> None:
        """Write own encryption bundle for a peer."""
        self.connections.peering_con.publish_key_bundle(peer_email, bundle_json)

    def share_encryption_bundles_folder(self, peer_email: str) -> None:
        """Share the bundles folder with a peer."""
        self.connections.peering_con.grant_key_bundle_read(peer_email)

    def read_peer_encryption_bundle(self, peer_email: str) -> str | None:
        """Read encryption bundle that peer wrote for us."""
        return self.connections.peering_con.read_peer_key_bundle(peer_email)

    # =========================================================================
    # GENERIC PREFIX-PARAMETERIZED COLLECTION METHODS (with encryption)
    # =========================================================================

    def owner_create_collection_folder(
        self, prefix: str, tag: str, content_hash: str, owner_email: str
    ) -> str:
        return self.connections.collections_con.create(
            prefix, tag, content_hash, owner_email
        )

    def owner_tag_collection_as_any(
        self, prefix: str, tag: str, content_hash: str
    ) -> None:
        self.connections.collections_con.mark_shared_with_any(prefix, tag, content_hash)

    def owner_share_collection(
        self, prefix: str, tag: str, content_hash: str, users: list[str]
    ) -> None:
        self.connections.collections_con.grant_read(prefix, tag, content_hash, users)

    def owner_upload_collection_files(
        self,
        prefix: str,
        tag: str,
        content_hash: str,
        files: dict[str, bytes],
        recipient_email: str | None = None,
    ) -> None:
        """Upload collection files, encrypting each file if encryption is enabled."""
        if recipient_email and self.peer_store:
            files = {
                name: self.peer_store.encrypt_if_needed(recipient_email, data)
                for name, data in files.items()
            }
        self.connections.collections_con.upload(prefix, tag, content_hash, files)

    def owner_list_collections(self, prefix: str) -> list[str]:
        return self.connections.collections_con.list_mine(prefix)

    def owner_list_all_collections_with_permissions(
        self, prefix: str
    ) -> list[FileCollection]:
        return self.connections.collections_con.list_mine_with_permissions(prefix)

    def owner_delete_collection(self, prefix: str, tag: str) -> None:
        self.connections.collections_con.delete(prefix, tag)

    def watcher_list_collections(self, prefix: str) -> list[dict]:
        return self.connections.collections_con.list_shared_with_me(prefix)

    def watcher_download_collection(
        self, prefix: str, tag: str, content_hash: str, owner_email: str
    ) -> dict[str, bytes]:
        files = self.connections.collections_con.download(
            prefix, tag, content_hash, owner_email
        )
        if self.peer_store and owner_email:
            files = {
                name: self.peer_store.decrypt_dataset_if_needed(owner_email, data)
                for name, data in files.items()
            }
        return files

    def write_peer_info_file(self, peer_info: "PeerInfo") -> None:
        """Write the peer info file to own SyftBox folder."""
        self.connections.peering_con.publish_peer_info(peer_info)

    def read_own_peer_info_file(self) -> Optional["PeerInfo"]:
        """Read the peer info file from own SyftBox folder."""
        return self.connections.peering_con.read_own_peer_info()

    def read_peer_info_file(self, peer_email: str) -> Optional["PeerInfo"]:
        """Read the peer info file from a peer's SyftBox folder."""
        return self.connections.peering_con.read_peer_info(peer_email)

    def share_peer_info_file_with_peer(
        self, peer_email: str, peer_info: "PeerInfo"
    ) -> None:
        """Share the peer info file with a peer so they can read it."""
        self.connections.peering_con.grant_peer_info_read(peer_email, peer_info)

    def watcher_get_collection_file_metadatas(
        self, prefix: str, tag: str, content_hash: str, owner_email: str
    ) -> List[dict]:
        return self.connections.collections_con.list_files(
            prefix, tag, content_hash, owner_email
        )

    def watcher_download_collection_file(self, file_id: str, owner_email: str) -> bytes:
        data = self.connections.collections_con.fetch_file(file_id)
        data = self.peer_store.decrypt_dataset_if_needed(owner_email, data)
        return data

    # =========================================================================
    # MISC
    # =========================================================================

    def owner_get_all_accepted_event_file_ids(
        self, since_timestamp: float | None = None
    ) -> List[str]:
        return self.connections.owner_store_con.list_event_handles(since_timestamp)

    def delete_all(self) -> int:
        """Delete everything this account stores; return how many files and
        folders went."""
        return self.connections.owner_store_con.delete_all()

    def reset_caches(self):
        for connection in self.connections.all():
            connection.reset_caches()

    def delete_file_by_id(self, file_id: str):
        self.connections.collections_con.delete_by_handle(file_id)

    # =========================================================================
    # CHECKPOINT METHODS
    # =========================================================================

    def upload_checkpoint(self, checkpoint: Checkpoint) -> str:
        """Serialize, encrypt, and upload a checkpoint."""
        data = checkpoint.as_compressed_data()
        data = self.peer_store.encrypt_for_self_if_needed(data)
        return self.connections.owner_store_con.put_checkpoint(
            checkpoint.filename, data
        )

    def get_latest_checkpoint(self) -> Checkpoint | None:
        """Download, decrypt, and deserialize the latest checkpoint."""
        raw = self.connections.owner_store_con.latest_checkpoint()
        if raw is None:
            return None
        try:
            raw = self.peer_store.decrypt_and_verify_for_self_if_needed(raw)
            return Checkpoint.from_compressed_data(raw)
        except Exception as e:
            logger.warning(f"Failed to load checkpoint: {e}")
            return None

    def get_events_count_since_checkpoint(
        self, checkpoint_timestamp: float | None
    ) -> int:
        """Count events created after the checkpoint timestamp."""
        return self.connections.owner_store_con.count_events_since(checkpoint_timestamp)

    def get_events_messages_since_timestamp(
        self, since_timestamp: float
    ) -> List[FileChangeEventsMessage]:
        """Download, decrypt, and deserialize events since a timestamp."""
        raw_list = self.connections.owner_store_con.fetch_events_since(since_timestamp)
        return [
            FileChangeEventsMessage.from_compressed_data(
                self.peer_store.decrypt_and_verify_for_self_if_needed(raw)
            )
            for raw in raw_list
        ]

    # =========================================================================
    # INCREMENTAL CHECKPOINT METHODS
    # =========================================================================

    def upload_incremental_checkpoint(self, checkpoint: IncrementalCheckpoint) -> str:
        """Serialize, encrypt, and upload an incremental checkpoint."""
        data = checkpoint.as_compressed_data()
        data = self.peer_store.encrypt_for_self_if_needed(data)
        return self.connections.owner_store_con.put_incremental(
            checkpoint.filename, data
        )

    def get_all_incremental_checkpoints(self) -> List[IncrementalCheckpoint]:
        """Download, decrypt, and deserialize all incremental checkpoints."""
        raw_list = self.connections.owner_store_con.all_incrementals()
        checkpoints = []
        for raw in raw_list:
            try:
                raw = self.peer_store.decrypt_and_verify_for_self_if_needed(raw)
                cp = IncrementalCheckpoint.from_compressed_data(raw)
                checkpoints.append(cp)
            except Exception as e:
                logger.warning(f"Failed to load incremental checkpoint: {e}")
                continue
        return sorted(checkpoints, key=lambda c: c.sequence_number)

    def get_incremental_checkpoint_count(self) -> int:
        """Get the number of incremental checkpoints."""
        return self.connections.owner_store_con.incremental_count()

    def get_next_incremental_sequence_number(self) -> int:
        """Get the next sequence number for incremental checkpoints."""
        return self.connections.owner_store_con.next_incremental_sequence()

    def delete_all_incremental_checkpoints(self) -> None:
        """Delete all incremental checkpoints from the storage backend."""
        self.connections.owner_store_con.delete_incrementals()

    # =========================================================================
    # ROLLING STATE METHODS
    # =========================================================================

    def upload_rolling_state(self, rolling_state: RollingState) -> str:
        """Serialize, encrypt, and upload rolling state."""
        data = rolling_state.as_compressed_data()
        data = self.peer_store.encrypt_for_self_if_needed(data)
        return self.connections.owner_store_con.put_rolling_state(
            rolling_state.filename, data
        )

    def get_rolling_state(self) -> RollingState | None:
        """Download, decrypt, and deserialize rolling state."""
        raw = self.connections.owner_store_con.get_rolling_state()
        if raw is None:
            return None
        try:
            raw = self.peer_store.decrypt_and_verify_for_self_if_needed(raw)
            return RollingState.from_compressed_data(raw)
        except Exception as e:
            logger.warning(f"Failed to load rolling state: {e}")
            return None

    def delete_rolling_state(self) -> None:
        """Delete rolling state from the storage backend."""
        self.connections.owner_store_con.delete_rolling_state()

    # =========================================================================
    # WATCHER STATE (self-encrypted at rest when encryption enabled)
    # =========================================================================

    def watcher_upload_checkpoint(self, peer_email: str, archive_path: Path) -> None:
        """Save the file ``archive_path``, the checkpoint archive of
        ``peer_email``, in place of the previous one."""
        self._upload_watcher_state(
            self.connections.watcher_store_con.put_checkpoint, peer_email, archive_path
        )

    def watcher_download_checkpoint(self, peer_email: str, target_path: Path) -> bool:
        """Write the saved checkpoint archive of ``peer_email``, decrypted, to
        the file ``target_path``. False if there is none.

        Raises:
            ValueError: if this DS key cannot decrypt it.
        """
        return self._download_watcher_state(
            self.connections.watcher_store_con.get_checkpoint,
            peer_email,
            target_path,
            "checkpoint",
        )

    def watcher_upload_rolling_state(self, peer_email: str, archive_path: Path) -> None:
        """Save the file ``archive_path``, the rolling state archive of
        ``peer_email``, in place of the previous one."""
        self._upload_watcher_state(
            self.connections.watcher_store_con.put_rolling_state,
            peer_email,
            archive_path,
        )

    def watcher_download_rolling_state(
        self, peer_email: str, target_path: Path
    ) -> bool:
        """Write the saved rolling state archive of ``peer_email``, decrypted,
        to the file ``target_path``. False if there is none.

        Raises:
            ValueError: if this DS key cannot decrypt it.
        """
        return self._download_watcher_state(
            self.connections.watcher_store_con.get_rolling_state,
            peer_email,
            target_path,
            "rolling state",
        )

    def _upload_watcher_state(
        self,
        upload: Callable[[str, BinaryIO], None],
        peer_email: str,
        archive_path: Path,
    ) -> None:
        """Upload the file ``archive_path`` for ``peer_email`` with ``upload``.
        When this client requires encryption, the file is first encrypted with
        this DS key into a temporary file, one segment at a time."""
        if not self.peer_store.requires_encryption:
            with open(archive_path, "rb") as archive:
                upload(peer_email, archive)
            return
        with tempfile.TemporaryDirectory() as temp_folder:
            encrypted_path = Path(temp_folder) / ENCRYPTED_ARCHIVE_FILE_NAME
            self.peer_store.encrypt_file_for_self(archive_path, encrypted_path)
            with open(encrypted_path, "rb") as encrypted:
                upload(peer_email, encrypted)

    def _download_watcher_state(
        self,
        download: Callable[[str, BinaryIO], bool],
        peer_email: str,
        target_path: Path,
        kind: str,
    ) -> bool:
        """Write what ``download`` gives for ``peer_email`` to the file
        ``target_path``. When this client requires encryption, it downloads to a
        temporary file, which is then decrypted one segment at a time. ``kind``
        names the state in errors. False if there is none.

        Raises:
            ValueError: if this DS key cannot decrypt it.
        """
        if not self.peer_store.requires_encryption:
            with open(target_path, "wb") as target:
                return download(peer_email, target)
        with tempfile.TemporaryDirectory() as temp_folder:
            encrypted_path = Path(temp_folder) / ENCRYPTED_ARCHIVE_FILE_NAME
            with open(encrypted_path, "wb") as encrypted:
                if not download(peer_email, encrypted):
                    return False
            self._decrypt_watcher_state(encrypted_path, target_path, kind, peer_email)
        return True

    def watcher_peers_with_saved_state(self) -> list[str]:
        """The DOs whose checkpoint or rolling state the DS saved."""
        return self.connections.watcher_store_con.peers_with_saved_state()

    def _decrypt_watcher_state(
        self, encrypted_path: Path, target_path: Path, kind: str, peer_email: str
    ) -> None:
        """Decrypt the file ``encrypted_path`` with this DS key into the file
        ``target_path``. ``kind`` names the state in errors.

        Raises:
            ValueError: if this DS key cannot decrypt it.
        """
        try:
            self.peer_store.decrypt_and_verify_file_for_self(
                encrypted_path, target_path
            )
        except ValueError as e:
            raise ValueError(
                f"This DS key cannot decrypt the {kind} of {peer_email}. Log in "
                "with the key_file of the key that saved it."
            ) from e

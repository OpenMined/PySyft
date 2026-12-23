"""
Rolling state data models for syft.

A rolling state keeps the latest state of each file since the last checkpoint,
enabling fast sync by downloading checkpoint + rolling_state instead of many
individual event files.

Flow:
1. Checkpoint created at event N (threshold reached)
2. Events N+1 to M update rolling state (keeping only latest per file)
3. On fresh login: download checkpoint + rolling_state = 2 API calls
4. When new checkpoint is created, rolling state is deleted and reset
"""

from typing import BinaryIO, List
from uuid import UUID

from pydantic import Field, PrivateAttr, field_validator
from syft_migration import MigratableObject

from syft.migrations import load_own_state, own_state_registry
from syft.sync.utils.syftbox_utils import lowercase_email
from syft.sync.events.file_change_event import (
    FileChangeEvent,
    FileChangeEventsMessage,
    StoredFileChangeEvent,
)
from syft.sync.sync.caches.checkpoint_state_folder import (
    CheckpointStateFolder,
    read_content_archive,
    write_content_archive,
)
from syft.sync.utils.syftbox_utils import (
    compress_data,
    create_event_timestamp,
    uncompress_data,
)

ROLLING_STATE_FILENAME_PREFIX = "rolling_state"
ROLLING_STATE_CANONICAL_NAME = "RollingState"
STORED_ROLLING_STATE_CANONICAL_NAME = "StoredRollingState"
# The JSON file of a stored rolling state, in its folder and its archive.
ROLLING_STATE_JSON_NAME = "rolling_state.json"


class RollingStateV1(MigratableObject, registry=own_state_registry):
    """A rolling state saved before version 2. It is only read, to upgrade it."""

    canonical_name: str = ROLLING_STATE_CANONICAL_NAME
    version: str = "1"
    timestamp: float = Field(default_factory=create_event_timestamp)
    email: str
    base_checkpoint_timestamp: float  # Timestamp of the checkpoint this builds on
    last_event_timestamp: float | None = None  # Timestamp of last event included
    events: List[FileChangeEvent] = Field(default_factory=list)

    @field_validator("email")
    @classmethod
    def _lowercase_email(cls, email: str) -> str:
        return lowercase_email(email)


class RollingStateV2(RollingStateV1):
    """
    Rolling state keeps the latest state of each file since the last checkpoint.

    This provides an optimization for initial sync:
    - Without rolling state: download checkpoint + N individual event files
    - With rolling state: download checkpoint + 1 rolling state file

    The rolling state is updated after each event and deleted when a new
    checkpoint is created.
    """

    version: str = "2"
    # The ids of the events messages that a DS received from this owner, from
    # ``OUTBOX_LOOKBACK_SECONDS`` before the newest on. The owner's own rolling
    # state keeps none.
    received_msg_ids: List[str] = Field(default_factory=list)

    @property
    def filename(self) -> str:
        """Generate filename for this rolling state."""
        return f"{ROLLING_STATE_FILENAME_PREFIX}_{self.timestamp}.tar.gz"

    @property
    def event_count(self) -> int:
        """Number of events in this rolling state."""
        return len(self.events)

    def add_event(self, event: FileChangeEvent) -> None:
        """
        Add a single event to the rolling state.

        Only keeps the latest event per file path. If an event for the same
        path already exists, it is replaced with the new event.
        """
        # Remove any existing event for the same file path
        self.events = [
            e for e in self.events if e.path_in_datasite != event.path_in_datasite
        ]
        self.events.append(event)
        self.last_event_timestamp = event.timestamp
        self.timestamp = create_event_timestamp()

    def add_events_message(self, events_message: FileChangeEventsMessage) -> None:
        """
        Add all events from a message to the rolling state.

        Only keeps the latest event per file path. Events within the message
        are processed in order, and later events for the same path replace
        earlier ones.
        """
        for event in events_message.events:
            # Remove any existing event for the same file path
            self.events = [
                e for e in self.events if e.path_in_datasite != event.path_in_datasite
            ]
            self.events.append(event)
        if events_message.events:
            self.last_event_timestamp = max(e.timestamp for e in events_message.events)
        self.timestamp = create_event_timestamp()

    def clear(self, new_base_checkpoint_timestamp: float) -> None:
        """
        Clear events and reset for a new checkpoint.

        Args:
            new_base_checkpoint_timestamp: Timestamp of the new checkpoint
        """
        self.events = []
        self.base_checkpoint_timestamp = new_base_checkpoint_timestamp
        self.last_event_timestamp = None
        self.timestamp = create_event_timestamp()

    def as_compressed_data(self) -> bytes:
        """Compress rolling state for storage."""
        return compress_data(self.model_dump_json().encode("utf-8"))

    @classmethod
    def from_compressed_data(cls, data: bytes) -> "RollingStateV2":
        """Load rolling state from compressed data.

        Raises:
            ValueError: if the data is not a rolling state, or a later client
                saved it.
        """
        return cls.from_json(uncompress_data(data))

    @classmethod
    def from_json(cls, data: bytes) -> "RollingStateV2":
        """Load rolling state from its JSON.

        Raises:
            ValueError: if the JSON is not a rolling state, or a later client
                saved it.
        """
        return load_own_state(data, ROLLING_STATE_CANONICAL_NAME)

    @classmethod
    def filename_to_timestamp(cls, filename: str) -> float | None:
        """Extract timestamp from rolling state filename."""
        try:
            # Format: rolling_state_<timestamp>.tar.gz
            if not filename.startswith(ROLLING_STATE_FILENAME_PREFIX):
                return None
            parts = filename.replace(".tar.gz", "").split("_")
            # rolling_state_<timestamp> -> ["rolling", "state", "<timestamp>"]
            if len(parts) >= 3:
                return float(parts[2])
            return None
        except (ValueError, IndexError):
            return None


@own_state_registry.migration(ROLLING_STATE_CANONICAL_NAME, "1", "2")
def _rolling_state_v1_to_v2(rolling_state: RollingStateV1) -> RollingStateV2:
    # Version 1 kept no received message ids.
    return RollingStateV2(
        timestamp=rolling_state.timestamp,
        email=rolling_state.email,
        base_checkpoint_timestamp=rolling_state.base_checkpoint_timestamp,
        last_event_timestamp=rolling_state.last_event_timestamp,
        events=rolling_state.events,
    )


class StoredRollingStateV1(MigratableObject, registry=own_state_registry):
    """The changes a DS received from a DO since the DO's checkpoint, and the
    ids of the events messages it received lately.

    It holds the latest event of each path, and only its metadata: the content
    of each event is a file in the DO's checkpoint state folder. Adding an
    event writes no content, because the event was stored when it was received.
    """

    canonical_name: str = STORED_ROLLING_STATE_CANONICAL_NAME
    version: str = "1"
    timestamp: float = Field(default_factory=create_event_timestamp)
    email: str
    base_checkpoint_timestamp: float  # Timestamp of the checkpoint this builds on
    last_event_timestamp: float | None = None  # Timestamp of last event included
    events: List[StoredFileChangeEvent] = Field(default_factory=list)
    # The ids of the events messages that the DS received from this DO, from
    # ``OUTBOX_LOOKBACK_SECONDS`` before the newest on.
    received_msg_ids: List[str] = Field(default_factory=list)

    # The content of the events that ``add_event`` or ``clear`` dropped. The
    # next ``save`` deletes it, once the saved JSON no longer points to it.
    _dropped_content_ids: List[UUID] = PrivateAttr(default_factory=list)

    @field_validator("email")
    @classmethod
    def _lowercase_email(cls, email: str) -> str:
        return lowercase_email(email)

    @property
    def event_count(self) -> int:
        """Number of events in this rolling state."""
        return len(self.events)

    def content_ids(self) -> list[UUID]:
        """The ids of the content files the events point to."""
        return [event.id for event in self.events if not event.is_deleted]

    def add_event(self, event: StoredFileChangeEvent) -> None:
        """Add ``event``, in place of the event of the same path."""
        same_path = [
            e for e in self.events if e.path_in_datasite == event.path_in_datasite
        ]
        self._drop_content_of(same_path)
        self.events = [
            e for e in self.events if e.path_in_datasite != event.path_in_datasite
        ]
        self.events.append(event)
        self.last_event_timestamp = event.timestamp
        self.timestamp = create_event_timestamp()

    def clear(self, new_base_checkpoint_timestamp: float) -> None:
        """Drop every event, after they went into the checkpoint of
        ``new_base_checkpoint_timestamp``. The received ids stay."""
        self._drop_content_of(self.events)
        self.events = []
        self.base_checkpoint_timestamp = new_base_checkpoint_timestamp
        self.last_event_timestamp = None
        self.timestamp = create_event_timestamp()

    def _drop_content_of(self, events: list[StoredFileChangeEvent]) -> None:
        self._dropped_content_ids += [e.id for e in events if not e.is_deleted]

    # --- In a checkpoint state folder ---

    def save(self, folder: CheckpointStateFolder) -> None:
        """Write the JSON of this rolling state to ``folder``, then delete the
        content of the events it dropped that no event points to any more."""
        folder.write_json(ROLLING_STATE_JSON_NAME, self.model_dump_json().encode())
        # An event received again keeps its id, so its dropped content can
        # still be in use.
        unused_content_ids = set(self._dropped_content_ids) - set(self.content_ids())
        for content_id in unused_content_ids:
            folder.delete_content(content_id)
        self._dropped_content_ids = []

    @classmethod
    def load(cls, folder: CheckpointStateFolder) -> "StoredRollingStateV1":
        """The rolling state saved in ``folder``.

        Raises:
            ValueError: if its JSON is damaged, or a later client saved it.
        """
        return cls.from_json(folder.read_json(ROLLING_STATE_JSON_NAME), folder)

    @classmethod
    def from_json(
        cls, data: bytes, folder: CheckpointStateFolder
    ) -> "StoredRollingStateV1":
        """The rolling state of the JSON ``data``, its events pointing to their
        content in ``folder``.

        Raises:
            ValueError: if ``data`` is not a rolling state, or a later client
                saved it.
        """
        return load_own_state(
            data, STORED_ROLLING_STATE_CANONICAL_NAME, folder.validation_context()
        )

    # --- As one archive ---

    def write_archive(self, target: BinaryIO, folder: CheckpointStateFolder) -> None:
        """Write a tar.gz of the JSON and the content of the events in
        ``folder`` to ``target``, one file at a time."""
        write_content_archive(
            target,
            ROLLING_STATE_JSON_NAME,
            self.model_dump_json().encode(),
            folder,
            self.content_ids(),
        )

    @classmethod
    def read_archive(
        cls, source: BinaryIO, folder: CheckpointStateFolder
    ) -> "StoredRollingStateV1":
        """The rolling state in the tar.gz ``source``, with the content of its
        events written to ``folder`` one file at a time.

        Raises:
            ValueError: if ``source`` is not a stored rolling state, or a later
                client saved it.
            tarfile.TarError: if ``source`` is not a tar.gz.
        """
        # A DS rolling state with its content inside the JSON is not read: only
        # dev builds saved one, no release did.
        json_by_name = read_content_archive(source, {ROLLING_STATE_JSON_NAME}, folder)
        return cls.from_json(json_by_name[ROLLING_STATE_JSON_NAME], folder)


# Current-version aliases: callers always work with the latest version.
RollingState = RollingStateV2
StoredRollingState = StoredRollingStateV1

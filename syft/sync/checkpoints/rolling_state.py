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

from pydantic import BaseModel, Field, PrivateAttr, field_validator

from syft.sync.utils.syftbox_utils import lowercase_email
from syft.sync.events.file_change_event import (
    FileChangeEvent,
    FileChangeEventsMessage,
    StoredFileChangeEvent,
)
from syft.sync.sync.caches.content_folder import (
    ContentFolder,
    read_content_archive,
    write_content_archive,
)
from syft.sync.utils.syftbox_utils import (
    COMPRESSED_DATA_MEMBER_NAME,
    compress_data,
    create_event_timestamp,
    uncompress_data,
)

ROLLING_STATE_FILENAME_PREFIX = "rolling_state"
# Version 2 keeps the content of each event in a file of its own; version 1
# kept it inside the JSON.
ROLLING_STATE_VERSION = 2
ROLLING_STATE_V1_VERSION = 1
# The JSON file of a version 2 rolling state, in its folder and its archive.
ROLLING_STATE_JSON_NAME = "rolling_state.json"


def raise_for_later_version(version: int, latest: int = ROLLING_STATE_VERSION) -> None:
    """Refuse a rolling state from a later client: one above ``latest``."""

    # A later client can change what a field holds while the object still
    # parses. The restore would then be wrong and silent. Every caller falls
    # back to a download of all events, so a refusal costs one slow cold start.
    if version > latest:
        raise ValueError(
            f"This rolling state has version {version}, and this client reads up "
            f"to version {latest}."
        )


class RollingStateV1(BaseModel):
    """
    A rolling state with the content of each event inside it, in memory. The DO
    keeps its own rolling state in this form, and a DS reads the rolling states
    it saved in this form before version 2.

    Rolling state keeps the latest state of each file since the last checkpoint.

    This provides an optimization for initial sync:
    - Without rolling state: download checkpoint + N individual event files
    - With rolling state: download checkpoint + 1 rolling state file

    The rolling state is updated after each event and deleted when a new
    checkpoint is created.
    """

    version: int = ROLLING_STATE_V1_VERSION
    timestamp: float = Field(default_factory=create_event_timestamp)
    email: str
    base_checkpoint_timestamp: float  # Timestamp of the checkpoint this builds on
    last_event_timestamp: float | None = None  # Timestamp of last event included
    events: List[FileChangeEvent] = Field(default_factory=list)
    # The ids of the events messages that a DS received from this owner, from
    # ``OUTBOX_LOOKBACK_SECONDS`` before the newest on. The owner's own rolling
    # state keeps none.
    received_msg_ids: List[str] = Field(default_factory=list)

    @field_validator("email")
    @classmethod
    def _lowercase_email(cls, email: str) -> str:
        return lowercase_email(email)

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
    def from_compressed_data(cls, data: bytes) -> "RollingStateV1":
        """Load rolling state from compressed data."""
        uncompressed_data = uncompress_data(data)
        return cls.from_json(uncompressed_data)

    @classmethod
    def from_json(cls, data: bytes) -> "RollingStateV1":
        """Load a rolling state from its JSON.

        Raises:
            ValueError: if the JSON is not a rolling state, or a later client
                saved it.
        """
        state = cls.model_validate_json(data)
        raise_for_later_version(state.version, ROLLING_STATE_V1_VERSION)
        return state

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


class RollingState(BaseModel):
    """The changes a DS received from a DO since the DO's checkpoint, and the
    ids of the events messages it received lately.

    It holds the latest event of each path, and only its metadata: the content
    of each event is a file in the DO's content folder. Adding an event writes
    no content, because the event was stored when it was received.
    """

    version: int = ROLLING_STATE_VERSION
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

    # --- In a content folder ---

    def save(self, folder: ContentFolder) -> None:
        """Write the JSON of this rolling state to ``folder``, then delete the
        content of the events it dropped."""
        folder.write_json(ROLLING_STATE_JSON_NAME, self.model_dump_json().encode())
        for content_id in self._dropped_content_ids:
            folder.delete_content(content_id)
        self._dropped_content_ids = []

    @classmethod
    def load(cls, folder: ContentFolder) -> "RollingState":
        """The rolling state saved in ``folder``.

        Raises:
            ValueError: if its JSON is damaged, or a later client saved it.
        """
        return cls.from_json(folder.read_json(ROLLING_STATE_JSON_NAME), folder)

    @classmethod
    def from_json(cls, data: bytes, folder: ContentFolder) -> "RollingState":
        """The rolling state of the JSON ``data``, its events pointing to their
        content in ``folder``.

        Raises:
            ValueError: if ``data`` is not a rolling state, or a later client
                saved it.
        """
        state = cls.model_validate_json(data, context=folder.validation_context())
        raise_for_later_version(state.version)
        return state

    # --- As one archive ---

    def write_archive(self, target: BinaryIO, folder: ContentFolder) -> None:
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
    def read_archive(cls, source: BinaryIO, folder: ContentFolder) -> "RollingState":
        """The rolling state in the tar.gz ``source``, with the content of its
        events written to ``folder`` one file at a time. A version 1 rolling
        state holds its content inside its JSON, so it is read into memory.

        Raises:
            ValueError: if ``source`` is not a rolling state, or a later client
                saved it.
            tarfile.TarError: if ``source`` is not a tar.gz.
        """
        json_files = read_content_archive(
            source, {ROLLING_STATE_JSON_NAME, COMPRESSED_DATA_MEMBER_NAME}, folder
        )
        if ROLLING_STATE_JSON_NAME in json_files:
            return cls.from_json(json_files[ROLLING_STATE_JSON_NAME], folder)
        version_1 = RollingStateV1.from_json(json_files[COMPRESSED_DATA_MEMBER_NAME])
        return cls.from_version_1(version_1, folder)

    @classmethod
    def from_version_1(
        cls, rolling_state: RollingStateV1, folder: ContentFolder
    ) -> "RollingState":
        """``rolling_state`` with the content of its events written to
        ``folder``."""
        return cls(
            timestamp=rolling_state.timestamp,
            email=rolling_state.email,
            base_checkpoint_timestamp=rolling_state.base_checkpoint_timestamp,
            last_event_timestamp=rolling_state.last_event_timestamp,
            events=[
                StoredFileChangeEvent.from_event(event, folder)
                for event in rolling_state.events
            ],
            received_msg_ids=rolling_state.received_msg_ids,
        )

"""
Checkpoint data models for syft.

Three types of checkpoints:
1. IncrementalCheckpoint - stores events for a range (e.g., events 1-50)
2. CheckpointV2 - full state snapshot with the content of each file inside it.
   The DO compacts into it.
3. Checkpoint - the same snapshot with the content of each file on disk. A DS
   folds its rolling state of a DO into it.

Flow (DO):
- Events accumulate in RollingStateV1
- At threshold (e.g., 50 events): RollingStateV1 → IncrementalCheckpoint
- After N incremental checkpoints: compact into single full CheckpointV2
"""

import io
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any, BinaryIO, Dict, List
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, field_validator

from syft.sync.sync.caches.content_folder import (
    CONTENT_FOLDER_CONTEXT_KEY,
    ContentFolder,
    read_content_archive,
    write_content_archive,
)
from syft.sync.utils.syftbox_utils import lowercase_email
from syft.sync.utils.file_content import content_bytes
from syft.sync.utils.syftbox_utils import (
    COMPRESSED_DATA_MEMBER_NAME,
    compress_data,
    create_event_timestamp,
    uncompress_data,
)

if TYPE_CHECKING:
    from syft.sync.events.file_change_event import (
        FileChangeEvent,
        StoredFileChangeEvent,
    )


CHECKPOINT_FILENAME_PREFIX = "checkpoint"
INCREMENTAL_CHECKPOINT_PREFIX = "incremental_checkpoint"
# Version 3 keeps the content of each file in a file of its own. Version 2
# stored it inside the JSON as base64 bytes, and version 1 as text.
CHECKPOINT_VERSION = 3
CHECKPOINT_V2_VERSION = 2
# The JSON file of a version 3 checkpoint, in its folder and its archive.
CHECKPOINT_JSON_NAME = "checkpoint.json"
# An incremental checkpoint holds events, whose format did not change.
INCREMENTAL_CHECKPOINT_VERSION = 1


def _check_version(version: int, latest: int, kind: str) -> None:
    """Refuse a checkpoint from a later client."""

    # A later client can change what a field holds while the object still parses.
    # The restore would then be wrong and silent. Every caller falls back to a
    # download of all events, so a refusal costs one slow cold start.

    if version > latest:
        raise ValueError(
            f"This {kind} has version {version}, and this client reads up to "
            f"version {latest}."
        )


def _upgrade_text_content(checkpoint: dict[str, Any]) -> dict[str, Any]:
    """A version 1 checkpoint as version 2: its text content as
    UTF-8 bytes. Version 1 held only text, so this gives the exact bytes."""
    files = [
        {**file, "content": file["content"].encode("utf-8")}
        for file in checkpoint["files"]
    ]
    return {**checkpoint, "version": CHECKPOINT_V2_VERSION, "files": files}


# Default compacting threshold: merge after this many incremental checkpoints
DEFAULT_COMPACTING_THRESHOLD = 4

# Default threshold for a checkpoint: this many events in the DO's rolling
# state, or this many paths in the rolling state that a DS keeps for a DO
DEFAULT_CHECKPOINT_EVENT_THRESHOLD = 50


class CheckpointFileV2(BaseModel):
    """Represents a single file in the checkpoint, with its content."""

    model_config = ConfigDict(ser_json_bytes="base64", val_json_bytes="base64")

    path: str  # Relative path in datasite (e.g., "public/syft_datasets/data.csv")
    hash: str  # Hash of the content (SHA256 hex string)
    content: bytes  # File content; text as UTF-8


class CheckpointV2(BaseModel):
    """
    A checkpoint with the content of each file inside it, in memory. The DO
    keeps its own checkpoints in this form, and a DS reads the checkpoints it
    saved in this form before version 3.

    A checkpoint is a complete snapshot of the current state.

    Contains all files and their hashes at a specific point in time.
    Used to speed up initial sync by avoiding downloading all historical events.
    """

    version: int = CHECKPOINT_V2_VERSION
    timestamp: float = Field(default_factory=create_event_timestamp)
    email: str
    last_event_timestamp: float | None = None  # Timestamp of last event included
    files: List[CheckpointFileV2] = []

    @field_validator("email")
    @classmethod
    def _lowercase_email(cls, email: str) -> str:
        return lowercase_email(email)

    @property
    def filename(self) -> str:
        """Generate filename for this checkpoint."""
        return f"{CHECKPOINT_FILENAME_PREFIX}_{self.timestamp}.tar.gz"

    @classmethod
    def filename_to_timestamp(cls, filename: str) -> float | None:
        """Extract timestamp from checkpoint filename."""
        try:
            # Format: checkpoint_<timestamp>.tar.gz
            if not filename.startswith(CHECKPOINT_FILENAME_PREFIX):
                return None
            parts = filename.replace(".tar.gz", "").split("_")
            if len(parts) >= 2:
                return float(parts[1])
            return None
        except (ValueError, IndexError):
            return None

    @classmethod
    def from_file_hashes_and_contents(
        cls,
        email: str,
        file_hashes: Dict[str, str],
        file_contents: Dict[str, str | bytes],
        last_event_timestamp: float | None = None,
    ) -> "CheckpointV2":
        """
        Create a checkpoint from file_hashes dict and file contents.

        Args:
            email: Data owner email
            file_hashes: Dict mapping path -> hash
            file_contents: Dict mapping path -> content
            last_event_timestamp: Timestamp of last event included in this checkpoint
        """
        files = []
        for path, hash_value in file_hashes.items():
            path_str = str(path)
            content = file_contents.get(path_str) or file_contents.get(path)
            if content is not None:
                files.append(
                    CheckpointFileV2(
                        path=path_str,
                        hash=hash_value,
                        content=content_bytes(content),
                    )
                )
        return cls(
            email=email,
            files=files,
            last_event_timestamp=last_event_timestamp,
        )

    def get_file_hashes(self) -> Dict[Path, str]:
        """Get file hashes as a dict mapping path to hash."""
        return {Path(f.path): f.hash for f in self.files}

    def get_file_contents(self) -> Dict[str, bytes]:
        """Get file contents as a dict mapping path to content."""
        return {f.path: f.content for f in self.files}

    def with_events(self, events: List["FileChangeEvent"]) -> "CheckpointV2":
        """A new checkpoint: these files with ``events`` applied in order. A
        change sets its file, and a delete removes it.

        Raises:
            ValueError: if a change has no content or no hash.
        """
        files = {file.path: file for file in self.files}
        last_event_timestamp = self.last_event_timestamp
        for event in events:
            path = str(event.path_in_datasite)
            if event.is_deleted:
                files.pop(path, None)
            elif event.content is None or event.new_hash is None:
                raise ValueError(
                    f"The change of {path} in {self.email} has no content or no hash."
                )
            else:
                files[path] = CheckpointFileV2(
                    path=path, hash=event.new_hash, content=content_bytes(event.content)
                )
            if last_event_timestamp is None or event.timestamp > last_event_timestamp:
                last_event_timestamp = event.timestamp
        return CheckpointV2(
            email=self.email,
            files=list(files.values()),
            last_event_timestamp=last_event_timestamp,
        )

    def as_compressed_data(self) -> bytes:
        """Compress checkpoint for storage."""
        return compress_data(self.model_dump_json().encode("utf-8"))

    @classmethod
    def from_compressed_data(cls, data: bytes) -> "CheckpointV2":
        """Load checkpoint from compressed data. A version 1 checkpoint, which
        held text content, loads as version 2."""
        return cls.from_json(uncompress_data(data))

    @classmethod
    def from_json(cls, data: bytes) -> "CheckpointV2":
        """Load a checkpoint from its JSON. A version 1 checkpoint, which held
        text content, loads as version 2.

        Raises:
            ValueError: if the JSON is not a checkpoint, or a later client
                saved it.
        """
        checkpoint = json.loads(data)
        _check_version(checkpoint["version"], CHECKPOINT_V2_VERSION, "checkpoint")
        if checkpoint["version"] <= 1:
            return cls.model_validate(_upgrade_text_content(checkpoint))
        return cls.model_validate_json(data)


class CheckpointFile(BaseModel):
    """One file of a checkpoint. Its content is a file in the DO's content
    folder, named by ``content_id``."""

    path: str  # Relative path in datasite (e.g., "public/syft_datasets/data.csv")
    hash: str  # Hash of the content (SHA256 hex string)
    content_id: UUID

    # The folder that holds the content. Not serialized: set when the file is
    # stored, or from the validation context when it is loaded.
    _content_folder: ContentFolder | None = PrivateAttr(default=None)

    def model_post_init(self, context: Any) -> None:
        if isinstance(context, dict):
            self._content_folder = context.get(CONTENT_FOLDER_CONTEXT_KEY)

    @classmethod
    def store(
        cls, path: str, file_hash: str, content: BinaryIO, folder: ContentFolder
    ) -> "CheckpointFile":
        """The file ``path``, with ``content`` copied to a new content file in
        ``folder``."""
        content_id = uuid4()
        folder.write_content(content_id, content)
        file = cls(path=path, hash=file_hash, content_id=content_id)
        file._content_folder = folder
        return file

    @property
    def content(self) -> bytes:
        """The content, read from its file."""
        with self.open_content() as content:
            return content.read()

    def open_content(self) -> BinaryIO:
        """The content as a stream, to copy it without reading it into memory.

        Raises:
            ValueError: if the file has no content folder.
        """
        if self._content_folder is None:
            raise ValueError(f"The checkpoint file {self.path} has no content folder.")
        return self._content_folder.open_content(self.content_id)


class Checkpoint(BaseModel):
    """Every file a DS received from a DO, up to the DO's last change before
    the checkpoint. It holds only the path and hash of each file: the content
    is a file in the DO's content folder.
    """

    version: int = CHECKPOINT_VERSION
    timestamp: float = Field(default_factory=create_event_timestamp)
    email: str
    last_event_timestamp: float | None = None  # Timestamp of last event included
    files: List[CheckpointFile] = []

    # The content of the files of the checkpoint this one was built from, that
    # this one no longer has. The next ``save`` deletes it, once the saved
    # JSON no longer points to it.
    _dropped_content_ids: List[UUID] = PrivateAttr(default_factory=list)

    @field_validator("email")
    @classmethod
    def _lowercase_email(cls, email: str) -> str:
        return lowercase_email(email)

    def content_ids(self) -> list[UUID]:
        """The ids of the content files the files point to."""
        return [file.content_id for file in self.files]

    def with_events(
        self, events: List["StoredFileChangeEvent"], folder: ContentFolder
    ) -> "Checkpoint":
        """A new checkpoint: these files with ``events`` applied in order. A
        change sets its file, with a copy of its content in ``folder``; a
        delete removes it.

        The copy, made on disk, lets the rolling state delete the content of
        its events without the checkpoint losing any.
        """
        files = {file.path: file for file in self.files}
        dropped_content_ids = []
        last_event_timestamp = self.last_event_timestamp
        for event in events:
            path = str(event.path_in_datasite)
            if path in files:
                dropped_content_ids.append(files.pop(path).content_id)
            if not event.is_deleted:
                with event.open_content() as content:
                    files[path] = CheckpointFile.store(
                        path, event.new_hash, content, folder
                    )
            if last_event_timestamp is None or event.timestamp > last_event_timestamp:
                last_event_timestamp = event.timestamp
        checkpoint = Checkpoint(
            email=self.email,
            files=list(files.values()),
            last_event_timestamp=last_event_timestamp,
        )
        checkpoint._dropped_content_ids = dropped_content_ids
        return checkpoint

    # --- In a content folder ---

    def save(self, folder: ContentFolder) -> None:
        """Write the JSON of this checkpoint to ``folder``, then delete the
        content of the files it dropped."""
        folder.write_json(CHECKPOINT_JSON_NAME, self.model_dump_json().encode())
        for content_id in self._dropped_content_ids:
            folder.delete_content(content_id)
        self._dropped_content_ids = []

    @classmethod
    def load(cls, folder: ContentFolder) -> "Checkpoint":
        """The checkpoint saved in ``folder``.

        Raises:
            ValueError: if its JSON is damaged, or a later client saved it.
        """
        return cls.from_json(folder.read_json(CHECKPOINT_JSON_NAME), folder)

    @classmethod
    def from_json(cls, data: bytes, folder: ContentFolder) -> "Checkpoint":
        """The checkpoint of the JSON ``data``, its files pointing to their
        content in ``folder``.

        Raises:
            ValueError: if ``data`` is not a checkpoint, or a later client
                saved it.
        """
        checkpoint = cls.model_validate_json(data, context=folder.validation_context())
        _check_version(checkpoint.version, CHECKPOINT_VERSION, "checkpoint")
        return checkpoint

    # --- As one archive ---

    def write_archive(self, target: BinaryIO, folder: ContentFolder) -> None:
        """Write a tar.gz of the JSON and the content of the files in
        ``folder`` to ``target``, one file at a time."""
        write_content_archive(
            target,
            CHECKPOINT_JSON_NAME,
            self.model_dump_json().encode(),
            folder,
            self.content_ids(),
        )

    @classmethod
    def read_archive(cls, source: BinaryIO, folder: ContentFolder) -> "Checkpoint":
        """The checkpoint in the tar.gz ``source``, with the content of its
        files written to ``folder`` one file at a time. A checkpoint before
        version 3 holds its content inside its JSON, so it is read into memory.

        Raises:
            ValueError: if ``source`` is not a checkpoint, or a later client
                saved it.
            tarfile.TarError: if ``source`` is not a tar.gz.
        """
        json_files = read_content_archive(
            source, {CHECKPOINT_JSON_NAME, COMPRESSED_DATA_MEMBER_NAME}, folder
        )
        if CHECKPOINT_JSON_NAME in json_files:
            return cls.from_json(json_files[CHECKPOINT_JSON_NAME], folder)
        version_2 = CheckpointV2.from_json(json_files[COMPRESSED_DATA_MEMBER_NAME])
        return cls.from_version_2(version_2, folder)

    @classmethod
    def from_version_2(
        cls, checkpoint: CheckpointV2, folder: ContentFolder
    ) -> "Checkpoint":
        """``checkpoint`` with the content of its files written to ``folder``."""
        return cls(
            timestamp=checkpoint.timestamp,
            email=checkpoint.email,
            last_event_timestamp=checkpoint.last_event_timestamp,
            files=[
                CheckpointFile.store(
                    file.path, file.hash, io.BytesIO(file.content), folder
                )
                for file in checkpoint.files
            ],
        )


class IncrementalCheckpoint(BaseModel):
    """
    An incremental checkpoint stores events for a specific range.

    Unlike a full Checkpoint (which stores complete file state), an incremental
    checkpoint stores FileChangeEvent objects - the same structure as RollingState.
    This enables efficient storage and simple compacting.

    Example: If checkpoint threshold is 50:
    - IncrementalCheckpoint #1: events 1-50
    - IncrementalCheckpoint #2: events 51-100
    - After compacting: single full Checkpoint with merged state
    """

    version: int = INCREMENTAL_CHECKPOINT_VERSION
    timestamp: float = Field(default_factory=create_event_timestamp)
    email: str
    sequence_number: int  # 1, 2, 3, ... (which checkpoint this is)
    events: List["FileChangeEvent"] = Field(default_factory=list)

    @field_validator("email")
    @classmethod
    def _lowercase_email(cls, email: str) -> str:
        return lowercase_email(email)

    @property
    def filename(self) -> str:
        """Generate filename: incremental_checkpoint_{seq}_{timestamp}.tar.gz"""
        return f"{INCREMENTAL_CHECKPOINT_PREFIX}_{self.sequence_number}_{self.timestamp}.tar.gz"

    @property
    def event_count(self) -> int:
        """Number of events in this checkpoint."""
        return len(self.events)

    @classmethod
    def filename_to_sequence_number(cls, filename: str) -> int | None:
        """Extract sequence number from filename."""
        try:
            if not filename.startswith(INCREMENTAL_CHECKPOINT_PREFIX):
                return None
            # Format: incremental_checkpoint_{seq}_{timestamp}.tar.gz
            parts = filename.replace(".tar.gz", "").split("_")
            # parts = ["incremental", "checkpoint", "{seq}", "{timestamp}"]
            if len(parts) >= 4:
                return int(parts[2])
            return None
        except (ValueError, IndexError):
            return None

    def as_compressed_data(self) -> bytes:
        """Compress for storage."""
        return compress_data(self.model_dump_json().encode("utf-8"))

    @classmethod
    def from_compressed_data(cls, data: bytes) -> "IncrementalCheckpoint":
        """Load from compressed data."""
        uncompressed_data = uncompress_data(data)
        checkpoint = cls.model_validate_json(uncompressed_data)
        _check_version(
            checkpoint.version, INCREMENTAL_CHECKPOINT_VERSION, "incremental checkpoint"
        )
        return checkpoint


# Import here to avoid circular imports
from syft.sync.events.file_change_event import FileChangeEvent  # noqa: E402

# Update forward references
IncrementalCheckpoint.model_rebuild()

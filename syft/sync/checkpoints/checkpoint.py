"""
Checkpoint data models for syft.

Two types of checkpoints:
1. IncrementalCheckpoint - stores events for a range (e.g., events 1-50)
2. Checkpoint - full state snapshot (used after compacting)

Flow:
- Events accumulate in RollingState
- At threshold (e.g., 50 events): RollingState → IncrementalCheckpoint
- After N incremental checkpoints: compact into single full Checkpoint
"""

from pathlib import Path
from typing import TYPE_CHECKING, Dict, List

from pydantic import BaseModel, ConfigDict, Field, field_validator
from syft_migration import MigratableObject

from syft.migrations import load_own_state, own_state_registry
from syft.sync.utils.syftbox_utils import lowercase_email
from syft.sync.utils.file_content import content_bytes
from syft.sync.utils.syftbox_utils import (
    compress_data,
    create_event_timestamp,
    uncompress_data,
)

if TYPE_CHECKING:
    from syft.sync.events.file_change_event import FileChangeEvent


CHECKPOINT_FILENAME_PREFIX = "checkpoint"
INCREMENTAL_CHECKPOINT_PREFIX = "incremental_checkpoint"
CHECKPOINT_CANONICAL_NAME = "Checkpoint"
INCREMENTAL_CHECKPOINT_CANONICAL_NAME = "IncrementalCheckpoint"


# Default compacting threshold: merge after this many incremental checkpoints
DEFAULT_COMPACTING_THRESHOLD = 4

# Default threshold for a checkpoint: this many events in the DO's rolling
# state, or this many paths in the rolling state that a DS keeps for a DO
DEFAULT_CHECKPOINT_EVENT_THRESHOLD = 50


class CheckpointFileV1(BaseModel):
    """A file in a version 1 checkpoint, which held text content only."""

    path: str
    hash: str
    content: str


class CheckpointV1(MigratableObject, registry=own_state_registry):
    """A checkpoint saved before version 2. It is only read, to upgrade it."""

    canonical_name: str = CHECKPOINT_CANONICAL_NAME
    version: str = "1"
    timestamp: float = Field(default_factory=create_event_timestamp)
    email: str
    last_event_timestamp: float | None = None  # Timestamp of last event included
    files: List[CheckpointFileV1] = []

    @field_validator("email")
    @classmethod
    def _lowercase_email(cls, email: str) -> str:
        return lowercase_email(email)


class CheckpointFileV2(BaseModel):
    """Represents a single file in the checkpoint."""

    model_config = ConfigDict(ser_json_bytes="base64", val_json_bytes="base64")

    path: str  # Relative path in datasite (e.g., "public/syft_datasets/data.csv")
    hash: str  # Hash of the content (SHA256 hex string)
    content: bytes  # File content; text as UTF-8


class CheckpointV2(CheckpointV1):
    """
    A checkpoint is a complete snapshot of the current state.

    Contains all files and their hashes at a specific point in time.
    Used to speed up initial sync by avoiding downloading all historical events.
    """

    version: str = "2"
    files: List[CheckpointFileV2] = []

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
        held text content, loads as the current version.

        Raises:
            ValueError: if the data is not a checkpoint, or a later client
                saved it.
        """
        return load_own_state(uncompress_data(data), CHECKPOINT_CANONICAL_NAME)


@own_state_registry.migration(CHECKPOINT_CANONICAL_NAME, "1", "2")
def _checkpoint_v1_to_v2(checkpoint: CheckpointV1) -> CheckpointV2:
    # Version 1 held only text, so its UTF-8 bytes are the exact content.
    files = [
        CheckpointFileV2(path=f.path, hash=f.hash, content=f.content.encode("utf-8"))
        for f in checkpoint.files
    ]
    return CheckpointV2(
        timestamp=checkpoint.timestamp,
        email=checkpoint.email,
        last_event_timestamp=checkpoint.last_event_timestamp,
        files=files,
    )


class IncrementalCheckpointV1(MigratableObject, registry=own_state_registry):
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

    canonical_name: str = INCREMENTAL_CHECKPOINT_CANONICAL_NAME
    version: str = "1"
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
    def from_compressed_data(cls, data: bytes) -> "IncrementalCheckpointV1":
        """Load from compressed data.

        Raises:
            ValueError: if the data is not an incremental checkpoint, or a later
                client saved it.
        """
        return load_own_state(
            uncompress_data(data), INCREMENTAL_CHECKPOINT_CANONICAL_NAME
        )


# Current-version aliases: callers always work with the latest version.
Checkpoint = CheckpointV2
CheckpointFile = CheckpointFileV2
IncrementalCheckpoint = IncrementalCheckpointV1

# Import here to avoid circular imports
from syft.sync.events.file_change_event import FileChangeEvent  # noqa: E402

# Update forward references
IncrementalCheckpoint.model_rebuild()

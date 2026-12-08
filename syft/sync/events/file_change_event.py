from typing import Any, BinaryIO, List, Literal
from pathlib import Path
from uuid import UUID, uuid4
import io
import json
from pydantic import (
    BaseModel,
    Field,
    PrivateAttr,
    model_validator,
    field_serializer,
    field_validator,
    computed_field,
)
from syft_migration import MigratableObject

from syft.sync.utils.syftbox_utils import lowercase_email
from syft.migrations import client_registry, load_current
from syft.sync.messages.proposed_filechange import ProposedFileChange
from syft.sync.utils.syftbox_utils import create_event_timestamp
from syft.sync.utils.syftbox_utils import compress_data
from syft.sync.utils.syftbox_utils import uncompress_data
from syft.sync.utils.file_content import (
    content_bytes,
    content_to_json,
    content_type_of,
    decode_content,
)
from syft.sync.sync.caches.checkpoint_state_folder import (
    CHECKPOINT_STATE_FOLDER_CONTEXT_KEY,
    CheckpointStateFolder,
)


FILE_CHANGE_FILENAME_PREFIX = "syfteventsmessagev3"
DEFAULT_EVENT_FILENAME_EXTENSION = ".tar.gz"


class FileChangeEventsMessageFileName(BaseModel):
    id: UUID = Field(default_factory=lambda: uuid4())
    timestamp: float = Field(default_factory=lambda: create_event_timestamp())
    extension: str = DEFAULT_EVENT_FILENAME_EXTENSION

    def as_string(self) -> str:
        return f"{FILE_CHANGE_FILENAME_PREFIX}_{self.timestamp}_{self.id}{DEFAULT_EVENT_FILENAME_EXTENSION}"

    def __eq__(self, other: Any) -> bool:
        if not isinstance(other, FileChangeEventsMessageFileName):
            return False
        return (
            self.id == other.id
            and self.timestamp == other.timestamp
            and self.extension == other.extension
        )

    @classmethod
    def from_string(cls, filename: str) -> "FileChangeEventsMessageFileName":
        try:
            parts = filename.split("_", 2)
            if len(parts) != 3:
                raise ValueError(f"Invalid filename: {filename}")
            timestamp = float(parts[1])

            id_with_ext = parts[2]
            _id = id_with_ext
            if _id.endswith(DEFAULT_EVENT_FILENAME_EXTENSION):
                _id = UUID(_id[: -len(DEFAULT_EVENT_FILENAME_EXTENSION)])
            return cls(id=_id, timestamp=timestamp)
        except Exception as e:
            raise ValueError(f"Invalid filename: {filename}") from e


class FileChangeEventV0(BaseModel):
    id: UUID
    path_in_datasite: Path
    datasite_email: str
    content: str | bytes | None = (
        None  # None for deletions, can be str or bytes for binary files
    )
    old_hash: str | None = None
    new_hash: str | None = None  # None for deletions
    is_deleted: bool = False
    submitted_timestamp: float
    timestamp: float

    @field_validator("datasite_email")
    @classmethod
    def _lowercase_email(cls, email: str) -> str:
        return lowercase_email(email)

    @computed_field
    @property
    def content_type(self) -> Literal["text", "binary"] | None:
        """Computed field that stores the content type for proper deserialization."""
        return content_type_of(self.content)

    @field_serializer("content", when_used="json")
    def serialize_content(self, value: str | bytes | None) -> str | None:
        """Serialize bytes as base64-encoded string for JSON."""
        return content_to_json(value)

    @property
    def path_in_syftbox(self) -> Path:
        return Path(self.datasite_email) / self.path_in_datasite

    @model_validator(mode="before")
    @classmethod
    def pre_init(cls, data: dict[str, Any]) -> dict[str, Any]:
        return decode_content(data)

    @model_validator(mode="after")
    def _check_change_has_content(self) -> "FileChangeEventV0":
        """A change that is not a delete has the content and the hash of its file.

        Raises:
            ValueError: if it has no content or no hash.
        """
        if not self.is_deleted and (self.content is None or self.new_hash is None):
            raise ValueError(
                f"The change of {self.path_in_datasite} in {self.datasite_email} "
                "is not a delete and has no content or no hash."
            )
        return self

    def open_content(self) -> BinaryIO:
        """The content as a stream of bytes, as
        ``StoredFileChangeEvent.open_content()`` gives it.

        Raises:
            ValueError: for a delete, which has no content.
        """
        if self.content is None:
            raise ValueError(f"The delete of {self.path_in_datasite} has no content.")
        return io.BytesIO(content_bytes(self.content))

    def eventfile_filepath(self) -> str:
        # TODO: remove
        return f"_{self.id}"

    @classmethod
    def from_proposed_filechange(
        cls,
        proposed_filechange: ProposedFileChange,
    ) -> "FileChangeEvent":
        return cls(
            path_in_datasite=proposed_filechange.path_in_datasite,
            content=proposed_filechange.content,
            id=proposed_filechange.id,
            old_hash=proposed_filechange.old_hash,
            new_hash=proposed_filechange.new_hash,
            submitted_timestamp=proposed_filechange.submitted_timestamp,
            timestamp=create_event_timestamp(),
            datasite_email=proposed_filechange.datasite_email,
            is_deleted=proposed_filechange.is_deleted,
        )

    def __hash__(self) -> int:
        # this is for comparing locally
        return hash(self.id)

    def __eq__(self, other: Any) -> bool:
        if not isinstance(other, FileChangeEventV0):
            return False
        return self.id == other.id


class StoredFileChangeEvent(BaseModel):
    """A file change event with its content in a file, not in memory. Its JSON
    holds no content: ``content`` reads the file.

    A DS keeps the events it receives in this form. ``FileChangeEvent`` is the
    form a DO sends them in, with the content inside the events message.
    """

    id: UUID
    path_in_datasite: Path
    datasite_email: str
    old_hash: str | None = None
    new_hash: str | None = None  # None for deletions
    is_deleted: bool = False
    submitted_timestamp: float
    timestamp: float
    # Whether the DO sent the content as text or as bytes; None for a delete.
    content_type: Literal["text", "binary"] | None = None

    # The folder that holds the content, in the file named by ``id``. Not
    # serialized: set when the event is stored, or from the validation context
    # when it is loaded.
    _checkpoint_state_folder: CheckpointStateFolder | None = PrivateAttr(default=None)

    def model_post_init(self, context: Any) -> None:
        if isinstance(context, dict):
            self._checkpoint_state_folder = context.get(
                CHECKPOINT_STATE_FOLDER_CONTEXT_KEY
            )

    @classmethod
    def from_event(
        cls, event: FileChangeEventV0, checkpoint_state_folder: CheckpointStateFolder
    ) -> "StoredFileChangeEvent":
        """Write the content of ``event`` to ``checkpoint_state_folder``, and return
        ``event`` without it."""
        if not event.is_deleted:
            with event.open_content() as content:
                checkpoint_state_folder.write_content(event.id, content)
        stored = cls.model_validate(event.model_dump(exclude={"content"}))
        stored._checkpoint_state_folder = checkpoint_state_folder
        return stored

    @property
    def path_in_syftbox(self) -> Path:
        return Path(self.datasite_email) / self.path_in_datasite

    @property
    def content(self) -> str | bytes:
        """The content, read from its file: text as str, as the DO sent it.

        Raises:
            ValueError: for a delete, which has no content.
        """
        with self.open_content() as content:
            data = content.read()
        return data.decode("utf-8") if self.content_type == "text" else data

    def open_content(self) -> BinaryIO:
        """The content as a stream, to copy it without reading it into memory.

        Raises:
            ValueError: for a delete, which has no content.
        """
        if self.is_deleted or self._checkpoint_state_folder is None:
            raise ValueError(f"The delete of {self.path_in_datasite} has no content.")
        return self._checkpoint_state_folder.open_content(self.id)


class FileChangeEventsMessageV0(MigratableObject, registry=client_registry):
    """The events wire envelope (DO -> watchers). The envelope is the migratable
    unit; its items are pinned to the exact version class, never a floating alias."""

    canonical_name: str = "FileChangeEventsMessage"
    version: str = "0"

    events: List[FileChangeEventV0]
    message_filepath: FileChangeEventsMessageFileName = Field(
        default_factory=lambda: FileChangeEventsMessageFileName()
    )

    @property
    def timestamp(self) -> float:
        return self.message_filepath.timestamp

    def as_compressed_data(self) -> bytes:
        return compress_data(self.model_dump_json().encode("utf-8"))

    @classmethod
    def from_compressed_data(cls, data: bytes) -> "FileChangeEventsMessage":
        """Decompress and load, upgraded to the latest version."""
        uncompressed_data = uncompress_data(data)
        return load_current(json.loads(uncompressed_data), "FileChangeEventsMessage")


# Current-version aliases: callers always work with the latest versions.
FileChangeEvent = FileChangeEventV0
FileChangeEventsMessage = FileChangeEventsMessageV0

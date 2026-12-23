import io
import json
import tarfile
from pathlib import Path
from typing import Any, BinaryIO, List, Literal
from uuid import UUID, uuid4

from pydantic import (
    BaseModel,
    Field,
    PrivateAttr,
    computed_field,
    field_serializer,
    field_validator,
    model_validator,
)
from syft_migration import MigratableObject

from syft.migrations import (
    client_migration_service,
    client_registry,
    get_versioned_class,
)
from syft.sync.messages.proposed_filechange import ProposedFileChange
from syft.sync.sync.caches.checkpoint_state_folder import (
    CHECKPOINT_STATE_FOLDER_CONTEXT_KEY,
    CheckpointStateFolder,
    add_archive_member,
    content_member_name,
    read_content_archive,
)
from syft.sync.utils.file_content import (
    content_bytes,
    content_to_json,
    content_type_of,
    decode_content,
)
from syft.sync.utils.syftbox_utils import (
    COMPRESSED_DATA_MEMBER_NAME,
    compress_data,
    create_event_timestamp,
    lowercase_email,
)

FILE_CHANGE_FILENAME_PREFIX = "syfteventsmessagev3"
DEFAULT_EVENT_FILENAME_EXTENSION = ".tar.gz"
EVENTS_MESSAGE_CANONICAL_NAME = "FileChangeEventsMessage"
# The JSON file of an events message in its content archive: the message
# without the content of its events.
MESSAGE_JSON_NAME = "message.json"
# The JSON file of an events message, in version 0 and from version 1 on.
MESSAGE_JSON_NAMES = {COMPRESSED_DATA_MEMBER_NAME, MESSAGE_JSON_NAME}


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

    @field_validator("datasite_email")
    @classmethod
    def _lowercase_email(cls, email: str) -> str:
        return lowercase_email(email)

    @model_validator(mode="after")
    def _check_change_has_hash(self) -> "StoredFileChangeEvent":
        """A change that is not a delete has the hash of its file.

        Raises:
            ValueError: if it has no hash.
        """
        if not self.is_deleted and self.new_hash is None:
            raise ValueError(
                f"The change of {self.path_in_datasite} in {self.datasite_email} "
                "is not a delete and has no hash."
            )
        return self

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

    canonical_name: str = EVENTS_MESSAGE_CANONICAL_NAME
    version: str = "0"

    events: List[FileChangeEventV0]
    message_filepath: FileChangeEventsMessageFileName = Field(
        default_factory=lambda: FileChangeEventsMessageFileName()
    )

    @property
    def timestamp(self) -> float:
        return self.message_filepath.timestamp

    def as_compressed_data(self) -> bytes:
        """A tar.gz of one JSON, with the content of each event inside it."""
        return compress_data(self.model_dump_json().encode("utf-8"))

    @classmethod
    def from_compressed_data(cls, data: bytes) -> "FileChangeEventsMessage":
        """Load a message of any version, upgraded to the latest version."""
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
            message_fields = json.loads(tar.extractfile(tar.next()).read())
            message_class = get_versioned_class(
                message_fields, EVENTS_MESSAGE_CANONICAL_NAME
            )
            message = message_class._load_with_content(message_fields, tar)
        latest_version = client_registry.latest_version(EVENTS_MESSAGE_CANONICAL_NAME)
        return client_migration_service.migrate(message, latest_version)

    @classmethod
    def extract_events(
        cls, source: BinaryIO, checkpoint_state_folder: CheckpointStateFolder
    ) -> list[StoredFileChangeEvent]:
        """Extract the events message of any version in the tar.gz ``source``:
        write the content of each change to ``checkpoint_state_folder``, and
        return the events, which hold none of it.

        Raises:
            MigrationError: if ``source`` is not an events message of a version
                this client reads.
            ValueError: if an event is not valid, a change has no content, or
                ``source`` holds an unknown file.
            tarfile.TarError: if ``source`` is not a tar.gz.
        """
        json_by_name = read_content_archive(
            source, MESSAGE_JSON_NAMES, checkpoint_state_folder
        )
        [message_json] = json_by_name.values()
        message_fields = json.loads(message_json)
        message_class = get_versioned_class(
            message_fields, EVENTS_MESSAGE_CANONICAL_NAME
        )
        return message_class._load_stored_events(
            message_fields, checkpoint_state_folder
        )

    @classmethod
    def _load_with_content(
        cls, message_fields: dict[str, Any], tar: tarfile.TarFile
    ) -> "FileChangeEventsMessageV0":
        """The message of ``message_fields``, the JSON in ``tar``, in memory."""
        return cls.model_validate(message_fields)

    @classmethod
    def _load_stored_events(
        cls,
        message_fields: dict[str, Any],
        checkpoint_state_folder: CheckpointStateFolder,
    ) -> list[StoredFileChangeEvent]:
        """The events of ``message_fields``, with their content moved from the
        JSON to ``checkpoint_state_folder``."""
        message = cls.model_validate(message_fields)
        return [
            StoredFileChangeEvent.from_event(event, checkpoint_state_folder)
            for event in message.events
        ]


class FileChangeEventsMessageV1(FileChangeEventsMessageV0):
    """The events a DO sends to a DS. Its archive holds ``message.json``, the
    message without the content of its events, and a ``content/<event id>`` file
    for each change, the same layout as the checkpoint state folder of the DS."""

    version: str = "1"

    def as_compressed_data(self) -> bytes:
        """A tar.gz of ``message.json`` and the content files."""
        message_json = self.model_dump_json(
            exclude={"events": {"__all__": {"content"}}}
        ).encode("utf-8")
        archive = io.BytesIO()
        with tarfile.open(fileobj=archive, mode="w:gz") as tar:
            add_archive_member(
                tar, MESSAGE_JSON_NAME, len(message_json), io.BytesIO(message_json)
            )
            for event in self.events:
                if not event.is_deleted:
                    content = content_bytes(event.content)
                    member_name = content_member_name(event.id)
                    add_archive_member(
                        tar, member_name, len(content), io.BytesIO(content)
                    )
        return archive.getvalue()

    @classmethod
    def _load_with_content(
        cls, message_fields: dict[str, Any], tar: tarfile.TarFile
    ) -> "FileChangeEventsMessageV1":
        """The message of ``message_fields``, with the content of each change
        read from its file in ``tar``."""
        for event in message_fields["events"]:
            if not event["is_deleted"]:
                content = tar.extractfile(content_member_name(event["id"])).read()
                is_text = event["content_type"] == "text"
                event["content"] = content.decode("utf-8") if is_text else content
        return cls.model_validate(message_fields)

    @classmethod
    def _load_stored_events(
        cls,
        message_fields: dict[str, Any],
        checkpoint_state_folder: CheckpointStateFolder,
    ) -> list[StoredFileChangeEvent]:
        """The events of ``message_fields``, whose content is already in
        ``checkpoint_state_folder``."""
        context = checkpoint_state_folder.validation_context()
        events = [
            StoredFileChangeEvent.model_validate(event, context=context)
            for event in message_fields["events"]
        ]
        change_ids = [event.id for event in events if not event.is_deleted]
        missing_ids = checkpoint_state_folder.missing_content(change_ids)
        if missing_ids:
            raise ValueError(
                f"The events message has no content for the changes {missing_ids}."
            )
        return events


@client_registry.migration(EVENTS_MESSAGE_CANONICAL_NAME, "0", "1")
def _events_message_v0_to_v1(
    message: FileChangeEventsMessageV0,
) -> FileChangeEventsMessageV1:
    return FileChangeEventsMessageV1(
        events=message.events, message_filepath=message.message_filepath
    )


@client_registry.migration(EVENTS_MESSAGE_CANONICAL_NAME, "1", "0")
def _events_message_v1_to_v0(
    message: FileChangeEventsMessageV1,
) -> FileChangeEventsMessageV0:
    return FileChangeEventsMessageV0(
        events=message.events, message_filepath=message.message_filepath
    )


# Current-version aliases: callers always work with the latest versions.
FileChangeEvent = FileChangeEventV0
FileChangeEventsMessage = FileChangeEventsMessageV1

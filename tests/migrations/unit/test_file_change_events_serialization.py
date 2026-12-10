"""The events envelope round-trips, and a blob without identity fields is refused."""

import io
import json
import tarfile
from uuid import uuid4

import pytest

from syft.migrations import client_registry
from syft.sync.events.file_change_event import (
    MESSAGE_JSON_NAME,
    FileChangeEvent,
    FileChangeEventsMessage,
    FileChangeEventsMessageV0,
    FileChangeEventV0,
)
from syft.sync.messages.proposed_filechange import ProposedFileChange
from syft.sync.sync.caches.checkpoint_state_folder import content_member_name
from syft.sync.utils.syftbox_utils import compress_data, get_event_hash_from_content
from syft_migration import MigrationError
from tests.unit.utils import memory_checkpoint_state_folder

# The two layouts of an events message: protocol 0 and protocol 1.
LAYOUTS = pytest.mark.parametrize(
    "layout", ["as_compressed_data", "as_content_archive"]
)


def _make_event(content) -> FileChangeEvent:
    """A change to ``content``, or a delete when ``content`` is None."""
    return FileChangeEvent(
        id=uuid4(),
        path_in_datasite="data/file.txt",
        datasite_email="do@test.org",
        content=content,
        new_hash=None if content is None else get_event_hash_from_content(content),
        is_deleted=content is None,
        submitted_timestamp=1752900000.0,
        timestamp=1752900001.0,
    )


def test_envelope_registered_items_not():
    assert client_registry.versions("FileChangeEventsMessage")
    assert not client_registry.versions("FileChangeEvent")
    assert FileChangeEventsMessage is FileChangeEventsMessageV0
    assert FileChangeEvent is FileChangeEventV0


def _archive_files(data: bytes) -> dict[str, bytes]:
    """The files in the tar.gz ``data``, by name."""
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
        return {member.name: tar.extractfile(member).read() for member in tar}


def _message_json(*events: FileChangeEvent) -> dict:
    """The ``message.json`` of a message of ``events``."""
    message = FileChangeEventsMessage(events=list(events))
    return json.loads(
        message.model_dump_json(exclude={"events": {"__all__": {"content"}}})
    )


def _content_archive(message_json: dict, files: dict[str, bytes]) -> io.BytesIO:
    """A content archive of ``message_json`` and ``files``, by name."""
    archive = io.BytesIO()
    files_by_name = {MESSAGE_JSON_NAME: json.dumps(message_json).encode(), **files}
    with tarfile.open(fileobj=archive, mode="w:gz") as tar:
        for name, data in files_by_name.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    archive.seek(0)
    return archive


@LAYOUTS
def test_round_trip_text_binary_and_deletion(layout):
    for content in ["hello", b"\x00\x01binary", None]:
        original = FileChangeEventsMessage(events=[_make_event(content)])
        restored = FileChangeEventsMessage.from_compressed_data(
            getattr(original, layout)()
        )
        assert restored.events[0].content == content
        assert restored.events[0].content_type == original.events[0].content_type
        assert restored.message_filepath == original.message_filepath


def test_corrupt_binary_content_refused():
    data = json.loads(_make_event(b"\x00\xff").model_dump_json())
    data["content"] += "!"

    with pytest.raises(ValueError):
        FileChangeEvent.model_validate(data)


def test_change_without_content_refused():
    data = json.loads(_make_event("hello").model_dump_json())
    data["content"] = None

    with pytest.raises(ValueError, match="no content or no hash"):
        FileChangeEvent.model_validate(data)


def test_identity_fields_on_the_wire():
    # load_as_latest would setdefault them back, so the round-trip alone
    # cannot catch a silently broken serialization of the identity fields.
    data = json.loads(
        FileChangeEventsMessage(events=[_make_event("x")]).model_dump_json()
    )
    assert data["canonical_name"] == "FileChangeEventsMessage"
    assert data["version"] == "0"


def test_blob_without_identity_fields_refused():
    message = FileChangeEventsMessage(events=[_make_event("hello")])
    data = json.loads(message.model_dump_json())
    del data["canonical_name"], data["version"]
    blob = compress_data(json.dumps(data).encode("utf-8"))

    with pytest.raises(MigrationError):
        FileChangeEventsMessage.from_compressed_data(blob)


def test_from_proposed_filechange_carries_identity_free_items():
    proposed = ProposedFileChange(
        path_in_datasite="data/file.txt",
        content="hello",
        datasite_email="do@test.org",
    )
    event = FileChangeEvent.from_proposed_filechange(proposed)
    assert event.id == proposed.id
    assert event.new_hash == proposed.new_hash
    # Items carry no identity fields on the wire; only envelopes do.
    assert "canonical_name" not in json.loads(event.model_dump_json())


def test_from_proposed_filechange_keeps_delete():
    proposed = ProposedFileChange(
        path_in_datasite="data/file.txt",
        old_hash="h1",
        datasite_email="do@test.org",
        is_deleted=True,
    )
    event = FileChangeEvent.from_proposed_filechange(proposed)
    assert event.is_deleted
    assert event.content is None


def test_content_archive_keeps_content_out_of_json():
    text, binary, delete = (
        _make_event("hello"),
        _make_event(b"\x00\xff"),
        _make_event(None),
    )
    message = FileChangeEventsMessage(events=[text, binary, delete])

    files = _archive_files(message.as_content_archive())

    message_json = json.loads(files.pop(MESSAGE_JSON_NAME))
    assert all("content" not in event for event in message_json["events"])
    assert files == {
        content_member_name(text.id): b"hello",
        content_member_name(binary.id): b"\x00\xff",
    }


@LAYOUTS
def test_store_events_writes_content_to_folder(layout):
    text, binary, delete = (
        _make_event("hello"),
        _make_event(b"\x00\xff"),
        _make_event(None),
    )
    message = FileChangeEventsMessage(events=[text, binary, delete])
    folder = memory_checkpoint_state_folder("do@test.org")

    stored = FileChangeEventsMessage.store_events(
        io.BytesIO(getattr(message, layout)()), folder
    )

    assert [e.id for e in stored] == [text.id, binary.id, delete.id]
    assert [stored[0].content, stored[1].content] == ["hello", b"\x00\xff"]
    assert stored[2].is_deleted
    assert "content" not in json.loads(stored[0].model_dump_json())
    assert folder.missing_content([text.id, binary.id]) == []
    assert folder.missing_content([delete.id]) == [delete.id]


def test_store_events_refuses_change_without_content_file():
    message_json = _message_json(_make_event("hello"))

    with pytest.raises(ValueError, match="no content for the changes"):
        FileChangeEventsMessage.store_events(
            _content_archive(message_json, {}),
            memory_checkpoint_state_folder("do@test.org"),
        )


def test_store_events_refuses_change_without_hash():
    event = _make_event("hello")
    message_json = _message_json(event)
    message_json["events"][0]["new_hash"] = None
    files = {content_member_name(event.id): b"hello"}

    with pytest.raises(ValueError, match="has no hash"):
        FileChangeEventsMessage.store_events(
            _content_archive(message_json, files),
            memory_checkpoint_state_folder("do@test.org"),
        )


def test_store_events_refuses_later_message_version():
    message_json = _message_json()
    message_json["version"] = "99"

    with pytest.raises(MigrationError):
        FileChangeEventsMessage.store_events(
            _content_archive(message_json, {}),
            memory_checkpoint_state_folder("do@test.org"),
        )


def test_store_events_lowercases_datasite_email():
    event = _make_event("hello")
    message_json = _message_json(event)
    message_json["events"][0]["datasite_email"] = "DO@Test.org"
    files = {content_member_name(event.id): b"hello"}

    [stored] = FileChangeEventsMessage.store_events(
        _content_archive(message_json, files),
        memory_checkpoint_state_folder("do@test.org"),
    )

    assert stored.datasite_email == "do@test.org"

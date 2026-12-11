"""The checkpoint state folder of a DS: the JSON files of its checkpoint and
rolling state, the content files they point to, and the tar.gz
of both that goes to Drive."""

import io
import json
import os
import tarfile
import tempfile
import tracemalloc
import uuid
from pathlib import Path

import pytest

from syft.sync.checkpoints.checkpoint import (
    Checkpoint,
    CheckpointFile,
    StoredCheckpoint,
)
from syft.sync.checkpoints.rolling_state import StoredRollingState
from syft.sync.events.file_change_event import FileChangeEvent, StoredFileChangeEvent
from syft.sync.sync.caches.cache_file_writer_connection import FSFileConnection
from syft.sync.sync.caches.checkpoint_state_folder import CheckpointStateFolder
from tests.unit.utils import get_mock_event

DO = "do@example.com"
LARGE_FILE_SIZE = 10 * 1024 * 1024


def _folder(base_dir: Path) -> CheckpointStateFolder:
    return CheckpointStateFolder(
        connection=FSFileConnection(base_dir=base_dir), path=DO
    )


def _rolling_state_with(
    events: list[FileChangeEvent], folder: CheckpointStateFolder
) -> StoredRollingState:
    """A rolling state of ``events``, their content stored in ``folder``."""
    rolling_state = StoredRollingState(email=DO, base_checkpoint_timestamp=0.0)
    for event in events:
        rolling_state.add_event(StoredFileChangeEvent.from_event(event, folder))
    return rolling_state


def _later_change(event: FileChangeEvent, content: str) -> FileChangeEvent:
    return event.model_copy(update={"id": uuid.uuid4(), "content": content})


def test_stored_event_reads_content_from_file_not_json(tmp_path):
    event = get_mock_event(f"{DO}/a.txt")

    stored = StoredFileChangeEvent.from_event(event, _folder(tmp_path))

    assert "content" not in json.loads(stored.model_dump_json())
    assert stored.content == event.content
    assert (tmp_path / DO / "content" / str(event.id)).read_text() == event.content


def test_stored_event_lowercases_datasite_email():
    event = get_mock_event(f"{DO}/a.txt")
    fields = {**event.model_dump(exclude={"content"}), "datasite_email": DO.upper()}

    stored = StoredFileChangeEvent.model_validate(fields)

    assert stored.datasite_email == DO


def test_stored_change_without_hash_refused():
    event = get_mock_event(f"{DO}/a.txt")
    fields = {**event.model_dump(exclude={"content"}), "new_hash": None}

    with pytest.raises(ValueError, match="has no hash"):
        StoredFileChangeEvent.model_validate(fields)


def test_rolling_state_archive_round_trip_keeps_content(tmp_path):
    event = get_mock_event(f"{DO}/a.txt")
    saved_folder = _folder(tmp_path / "saved")
    rolling_state = _rolling_state_with([event], saved_folder)
    archive = io.BytesIO()
    rolling_state.write_archive(archive, saved_folder)
    archive.seek(0)

    restored = StoredRollingState.read_archive(archive, _folder(tmp_path / "restored"))

    assert restored.model_dump() == rolling_state.model_dump()
    assert restored.events[0].content == event.content


def test_read_archive_refuses_file_outside_checkpoint_state_folder(tmp_path):
    archive = io.BytesIO()
    with tarfile.open(fileobj=archive, mode="w:gz") as tar:
        info = tarfile.TarInfo("../escaped.txt")
        info.size = 1
        tar.addfile(info, io.BytesIO(b"x"))
    archive.seek(0)

    with pytest.raises(ValueError, match="unknown file"):
        StoredRollingState.read_archive(archive, _folder(tmp_path / "restored"))
    assert not (tmp_path / "escaped.txt").exists()


def test_checkpoint_with_content_in_json_refused(tmp_path):
    # Only dev builds saved a DS checkpoint in this form, no release did.
    checkpoint = Checkpoint(
        email=DO, files=[CheckpointFile(path="a.bin", hash="h", content=b"\x00")]
    )
    archive = io.BytesIO(checkpoint.as_compressed_data())

    with pytest.raises(ValueError, match="unknown file"):
        StoredCheckpoint.read_archive(archive, _folder(tmp_path))


def test_save_deletes_content_of_replaced_event_after_json(tmp_path):
    folder = _folder(tmp_path)
    first = get_mock_event(f"{DO}/a.txt")
    rolling_state = _rolling_state_with([first], folder)
    rolling_state.save(folder)
    second = _later_change(first, "second version")

    rolling_state.add_event(StoredFileChangeEvent.from_event(second, folder))
    # The saved JSON still points to the first content until the next save.
    assert folder.missing_content([first.id, second.id]) == []
    rolling_state.save(folder)

    assert folder.missing_content([first.id, second.id]) == [first.id]


def test_fold_copies_content_so_rolling_state_deletes_its_own(tmp_path):
    folder = _folder(tmp_path)
    event = get_mock_event(f"{DO}/a.txt")
    rolling_state = _rolling_state_with([event], folder)
    rolling_state.save(folder)

    checkpoint = StoredCheckpoint(email=DO).with_events(rolling_state.events, folder)
    checkpoint.save(folder)
    rolling_state.clear(checkpoint.timestamp)
    rolling_state.save(folder)

    assert folder.missing_content([event.id]) == [event.id]
    assert folder.missing_content(checkpoint.content_ids()) == []
    assert checkpoint.files[0].content == event.content.encode()


def test_fold_archive_and_restore_keep_large_file_out_of_memory(tmp_path):
    saved_folder = _folder(tmp_path / "saved")
    # Random bytes: tarfile decompresses a whole read chunk at once, so a file
    # of zeros, which compresses about 1000 to 1, takes some MB while unpacked.
    large_event = get_mock_event(f"{DO}/large.bin").model_copy(
        update={"content": os.urandom(LARGE_FILE_SIZE)}
    )
    rolling_state = _rolling_state_with([large_event], saved_folder)
    del large_event
    syftbox = FSFileConnection(base_dir=tmp_path / "SyftBox")

    tracemalloc.start()
    try:
        checkpoint = StoredCheckpoint(email=DO).with_events(
            rolling_state.events, saved_folder
        )
        checkpoint.save(saved_folder)
        with tempfile.TemporaryFile() as archive:
            checkpoint.write_archive(archive, saved_folder)
            archive.seek(0)
            restored = StoredCheckpoint.read_archive(
                archive, _folder(tmp_path / "restored")
            )
        with restored.files[0].open_content() as content:
            syftbox.write_file_from(f"{DO}/large.bin", content)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert peak < LARGE_FILE_SIZE / 10
    assert (tmp_path / "SyftBox" / DO / "large.bin").stat().st_size == LARGE_FILE_SIZE

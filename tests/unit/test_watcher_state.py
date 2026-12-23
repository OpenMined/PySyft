import errno
import json
import os
import shutil
import tarfile
import tempfile
import time
import tracemalloc
import uuid
from collections.abc import Callable
from pathlib import Path

import pytest

from syft.sync.checkpoints.checkpoint import CHECKPOINT_JSON_NAME, StoredCheckpoint
from syft.sync.checkpoints.rolling_state import (
    ROLLING_STATE_JSON_NAME,
    StoredRollingState,
)
from syft.sync.connections.exceptions import ConnectionUnavailableError
from syft.sync.connections.types import MessageKind
from syft.sync.encryption_policy import EncryptionPolicy
from syft.sync.events.file_change_event import (
    FileChangeEvent,
    FileChangeEventsMessage,
    FileChangeEventsMessageV0,
)
from syft.sync.syftbox_manager import SyftboxManager, SyftboxManagerConfig
from syft.sync.sync.caches import datasite_watcher_cache
from syft.sync.sync.caches.cache_file_writer_connection import (
    InMemoryCacheFileConnection,
)
from syft.sync.sync.caches.checkpoint_state_folder import CheckpointStateFolder
from syft.sync.sync.caches.datasite_watcher_cache import (
    DataSiteWatcherCache,
    DataSiteWatcherCacheConfig,
)
from syft.sync.sync.constants import (
    CACHE_DIR,
    WATCHER_CHECKPOINT_STATE_DIR,
    WATCHER_MESSAGES_DIR,
)
from syft.sync.utils.syftbox_utils import (
    compress_data,
    get_event_hash_from_content,
)
from tests.unit.utils import (
    apply_events_message,
    get_mock_event,
    router_with_mock_connection,
    upload_without_keeping,
)

LARGE_FILE_SIZE = 10 * 1024 * 1024


def _pair_on_disk() -> tuple[SyftboxManager, SyftboxManager]:
    return SyftboxManager.pair_with_mock_drive_service_connection(
        use_in_memory_cache=False
    )


def _send_to_ds(
    do_manager: SyftboxManager,
    ds_manager: SyftboxManager,
    events: list[FileChangeEvent],
) -> None:
    do_manager._connection_router.owner_write_event_messages_to_outbox(
        ds_manager.email, FileChangeEventsMessage(events=events)
    )


def _deletion_of(event: FileChangeEvent) -> FileChangeEvent:
    return FileChangeEvent(
        id=uuid.uuid4(),
        path_in_datasite=event.path_in_datasite,
        datasite_email=event.datasite_email,
        old_hash=event.new_hash,
        is_deleted=True,
        submitted_timestamp=time.time(),
        timestamp=time.time(),
    )


def _watcher_cache(manager: SyftboxManager) -> DataSiteWatcherCache:
    syncer = manager.datasite_watcher_syncer
    assert syncer is not None
    return syncer.datasite_watcher_cache


def _restart_in_folder(ds_manager: SyftboxManager, syftbox_folder) -> SyftboxManager:
    """A new DS manager on the Drive of ``ds_manager`` and ``syftbox_folder``.
    It loads its peers, as a login does."""
    config = SyftboxManagerConfig._base_config_for_testing(
        email=ds_manager.email,
        syftbox_folder=syftbox_folder,
        has_ds_role=True,
        use_in_memory_cache=False,
    )
    restarted = SyftboxManager.from_config(
        config, ds_manager._connection_router.connections
    )
    restarted.load_peers()
    return restarted


def _restart_on_empty_folder(ds_manager: SyftboxManager, tmp_path) -> SyftboxManager:
    """A new DS manager on the Drive of ``ds_manager`` and an empty folder, as
    after a Colab runtime reset."""
    return _restart_in_folder(ds_manager, tmp_path / "SyftBox")


def _local_copy_folder(manager: SyftboxManager, do_email: str) -> Path:
    """The folder of the local copy of the state ``manager`` saved for ``do_email``."""
    return manager.syftbox_folder / CACHE_DIR / WATCHER_CHECKPOINT_STATE_DIR / do_email


def _drive_unreachable(*args, **kwargs):
    raise ConnectionUnavailableError("Drive cannot be reached")


def _saved_on_drive(
    download: Callable, read_archive: Callable, do_email: str
) -> StoredCheckpoint | StoredRollingState | None:
    """What ``download`` gives for ``do_email``, read by ``read_archive`` into
    a folder in memory, or None when Drive has none."""
    with tempfile.TemporaryDirectory() as temp_folder:
        archive_path = Path(temp_folder) / "archive"
        if not download(do_email, archive_path):
            return None
        folder = CheckpointStateFolder(
            connection=InMemoryCacheFileConnection(), path=do_email
        )
        with open(archive_path, "rb") as archive:
            return read_archive(archive, folder)


def _checkpoint_on_drive(
    manager: SyftboxManager, do_email: str
) -> StoredCheckpoint | None:
    """The checkpoint ``manager`` saved on its Drive for ``do_email``."""
    router = manager._connection_router
    return _saved_on_drive(
        router.watcher_download_checkpoint, StoredCheckpoint.read_archive, do_email
    )


def _rolling_state_on_drive(
    manager: SyftboxManager, do_email: str
) -> StoredRollingState | None:
    """The rolling state ``manager`` saved on its Drive for ``do_email``."""
    router = manager._connection_router
    return _saved_on_drive(
        router.watcher_download_rolling_state, StoredRollingState.read_archive, do_email
    )


def _changed(event: FileChangeEvent, content: str) -> FileChangeEvent:
    """A later change of the file of ``event``, to ``content``."""
    return event.model_copy(
        update={
            "id": uuid.uuid4(),
            "content": content,
            "old_hash": event.new_hash,
            "new_hash": get_event_hash_from_content(content),
            "timestamp": time.time(),
        }
    )


def test_restart_on_empty_folder_restores_files_and_cursor(tmp_path):
    ds_manager, do_manager = _pair_on_disk()
    event = get_mock_event(f"{do_manager.email}/result.txt")
    _send_to_ds(do_manager, ds_manager, [event])
    ds_manager.sync()

    restarted = _restart_on_empty_folder(ds_manager, tmp_path)

    restored = restarted.syftbox_folder / event.path_in_syftbox
    assert restored.read_text() == event.content
    cache = _watcher_cache(restarted)
    assert cache.sync_down(do_manager.email) == 0
    # The restore from Drive also wrote the local copy.
    assert (
        _local_copy_folder(restarted, do_manager.email) / ROLLING_STATE_JSON_NAME
    ).exists()


def test_restore_prefers_drive_over_local_copy():
    ds_manager, do_manager = _pair_on_disk()
    first = get_mock_event(f"{do_manager.email}/result.txt")
    _send_to_ds(do_manager, ds_manager, [first])
    ds_manager.sync()
    local_rolling_state = (
        _local_copy_folder(ds_manager, do_manager.email) / ROLLING_STATE_JSON_NAME
    )
    older_local_copy = local_rolling_state.read_bytes()
    _send_to_ds(do_manager, ds_manager, [_changed(first, "second version")])
    ds_manager.sync()
    local_rolling_state.write_bytes(older_local_copy)

    restarted = _restart_in_folder(ds_manager, ds_manager.syftbox_folder)

    restored = restarted.syftbox_folder / first.path_in_syftbox
    assert restored.read_text() == "second version"
    assert local_rolling_state.read_bytes() != older_local_copy


def test_restore_uses_local_copy_when_drive_unreachable(monkeypatch):
    ds_manager, do_manager = _pair_on_disk()
    event = get_mock_event(f"{do_manager.email}/result.txt")
    _send_to_ds(do_manager, ds_manager, [event])
    ds_manager.sync()
    (ds_manager.syftbox_folder / event.path_in_syftbox).unlink()
    watcher_store = ds_manager._connection_router.connections.watcher_store_con
    monkeypatch.setattr(watcher_store, "peers_with_saved_state", _drive_unreachable)

    restarted = _restart_in_folder(ds_manager, ds_manager.syftbox_folder)

    restored = restarted.syftbox_folder / event.path_in_syftbox
    assert restored.read_text() == event.content
    received_msg_ids = (
        _watcher_cache(ds_manager)
        .rolling_state_per_peer[do_manager.email]
        .received_msg_ids
    )
    restored_state = _watcher_cache(restarted).rolling_state_per_peer[do_manager.email]
    assert restored_state.received_msg_ids == received_msg_ids


def test_restore_uses_local_copy_when_drive_has_none():
    ds_manager, do_manager = _pair_on_disk()
    event = get_mock_event(f"{do_manager.email}/result.txt")
    _send_to_ds(do_manager, ds_manager, [event])
    ds_manager.sync()
    (ds_manager.syftbox_folder / event.path_in_syftbox).unlink()
    ds_manager._connection_router.connections.watcher_store_con.reset(do_manager.email)

    restarted = _restart_in_folder(ds_manager, ds_manager.syftbox_folder)

    restored = restarted.syftbox_folder / event.path_in_syftbox
    assert restored.read_text() == event.content


def test_damaged_local_copy_starts_empty_when_drive_has_none(caplog):
    ds_manager, do_manager = _pair_on_disk()
    _send_to_ds(do_manager, ds_manager, [get_mock_event(f"{do_manager.email}/a.txt")])
    ds_manager.sync()
    ds_manager._connection_router.connections.watcher_store_con.reset(do_manager.email)
    local_copy = _local_copy_folder(ds_manager, do_manager.email)
    (local_copy / ROLLING_STATE_JSON_NAME).write_bytes(b"damaged")

    restarted = _restart_in_folder(ds_manager, ds_manager.syftbox_folder)

    restored_state = _watcher_cache(restarted).rolling_state_per_peer[do_manager.email]
    assert restored_state.received_msg_ids == []
    assert "starts with no state" in caplog.text


def test_drive_unreachable_without_local_copy_raises(monkeypatch):
    """What Drive holds is unknown, and a DO started with no state would
    overwrite it at the next save."""
    ds_manager, do_manager = _pair_on_disk()
    _send_to_ds(do_manager, ds_manager, [get_mock_event(f"{do_manager.email}/a.txt")])
    ds_manager.sync()
    shutil.rmtree(_local_copy_folder(ds_manager, do_manager.email))
    watcher_store = ds_manager._connection_router.connections.watcher_store_con
    monkeypatch.setattr(watcher_store, "peers_with_saved_state", _drive_unreachable)

    with pytest.raises(ConnectionUnavailableError):
        _restart_in_folder(ds_manager, ds_manager.syftbox_folder)


def test_fold_reads_checkpoint_from_local_copy(monkeypatch):
    monkeypatch.setattr(datasite_watcher_cache, "DEFAULT_CHECKPOINT_EVENT_THRESHOLD", 1)
    ds_manager, do_manager = _pair_on_disk()
    router = ds_manager._connection_router

    with monkeypatch.context() as m:
        m.setattr(
            router.connections.watcher_store_con, "get_checkpoint", _drive_unreachable
        )
        for name in ("first.txt", "second.txt"):
            event = get_mock_event(f"{do_manager.email}/{name}")
            _send_to_ds(do_manager, ds_manager, [event])
            ds_manager.sync()

    checkpoint = _checkpoint_on_drive(ds_manager, do_manager.email)
    assert {file.path for file in checkpoint.files} == {"first.txt", "second.txt"}


def test_restart_after_checkpoint_keeps_deleted_file_deleted(tmp_path, monkeypatch):
    monkeypatch.setattr(datasite_watcher_cache, "DEFAULT_CHECKPOINT_EVENT_THRESHOLD", 2)
    ds_manager, do_manager = _pair_on_disk()
    kept = get_mock_event(f"{do_manager.email}/kept.txt")
    deleted = get_mock_event(f"{do_manager.email}/deleted.txt")
    _send_to_ds(do_manager, ds_manager, [kept, deleted])
    ds_manager.sync()
    assert _checkpoint_on_drive(ds_manager, do_manager.email) is not None
    _send_to_ds(do_manager, ds_manager, [_deletion_of(deleted)])
    ds_manager.sync()

    restarted = _restart_on_empty_folder(ds_manager, tmp_path)

    assert (restarted.syftbox_folder / kept.path_in_syftbox).exists()
    assert not (restarted.syftbox_folder / deleted.path_in_syftbox).exists()


def _encrypted_pair() -> tuple[SyftboxManager, SyftboxManager]:
    """A DS and a DO on disk that require encryption."""
    ds_manager, do_manager = SyftboxManager.pair_with_mock_drive_service_connection(
        use_in_memory_cache=False, encryption=True
    )
    return ds_manager, do_manager


def _rebooted_config(
    ds_manager: SyftboxManager, tmp_path, persist_watcher_state: bool = True
) -> SyftboxManagerConfig:
    """The config of ``ds_manager`` on an empty folder, so it gets a new key."""
    return SyftboxManagerConfig._base_config_for_testing(
        email=ds_manager.email,
        syftbox_folder=tmp_path / "SyftBox",
        has_ds_role=True,
        use_in_memory_cache=False,
        persist_watcher_state=persist_watcher_state,
        encryption_policy=EncryptionPolicy.REQUIRED,
    )


def test_restart_with_new_key_names_key_file(tmp_path):
    ds_manager, do_manager = _encrypted_pair()
    _send_to_ds(do_manager, ds_manager, [get_mock_event(f"{do_manager.email}/a.txt")])
    ds_manager.sync()

    restarted = SyftboxManager.from_config(
        _rebooted_config(ds_manager, tmp_path),
        ds_manager._connection_router.connections,
    )
    # Loading the peers finds the new key before the watcher state is read.
    with pytest.raises(ValueError, match="key file of this account"):
        restarted.load_peers()


def test_watcher_state_off_neither_saved_nor_restored(tmp_path):
    """An enclave keeps no watcher state: it saves none, and a boot with a new
    key reads none, even where an earlier run saved some."""
    ds_manager, do_manager = _encrypted_pair()
    router = ds_manager._connection_router
    _send_to_ds(do_manager, ds_manager, [get_mock_event(f"{do_manager.email}/a.txt")])
    ds_manager.sync()
    saved = _rolling_state_on_drive(ds_manager, do_manager.email.casefold())
    assert saved is not None

    _watcher_cache(ds_manager).persist_watcher_state = False
    _send_to_ds(do_manager, ds_manager, [get_mock_event(f"{do_manager.email}/b.txt")])
    ds_manager.sync()
    after_sync = _rolling_state_on_drive(ds_manager, do_manager.email.casefold())
    assert after_sync.model_dump() == saved.model_dump()

    rebooted = SyftboxManager.from_config(
        _rebooted_config(ds_manager, tmp_path, persist_watcher_state=False),
        router.connections,
    )
    assert not (
        rebooted.syftbox_folder / CACHE_DIR / WATCHER_CHECKPOINT_STATE_DIR
    ).exists()


def test_watcher_state_off_keeps_no_content():
    ds_email, do_email = "ds@example.com", "do@example.com"
    config = DataSiteWatcherCacheConfig(email=ds_email, persist_watcher_state=False)
    cache = DataSiteWatcherCache.from_config(
        config, router_with_mock_connection(ds_email)
    )
    event = get_mock_event(f"{do_email}/a.txt")

    apply_events_message(cache, FileChangeEventsMessage(events=[event]), do_email)

    assert cache.file_connection.read_file(f"{do_email}/a.txt") == event.content
    checkpoint_state_folder = cache._local_checkpoint_state_folder(do_email)
    assert checkpoint_state_folder.missing_content([event.id]) == [event.id]


def test_in_memory_cache_restores_watcher_state():
    ds_manager, do_manager = SyftboxManager.pair_with_mock_drive_service_connection()
    event = get_mock_event(f"{do_manager.email}/a.txt")
    _send_to_ds(do_manager, ds_manager, [event])
    ds_manager.sync()
    config = SyftboxManagerConfig._base_config_for_testing(
        email=ds_manager.email, has_ds_role=True
    )

    restarted = SyftboxManager.from_config(
        config, ds_manager._connection_router.connections
    )
    restarted.load_peers()

    restored = _watcher_cache(restarted)
    assert restored.file_hashes[event.path_in_syftbox] == event.new_hash
    received_msg_ids = (
        _watcher_cache(ds_manager)
        .rolling_state_per_peer[do_manager.email]
        .received_msg_ids
    )
    assert received_msg_ids
    assert restored.rolling_state_per_peer[do_manager.email].received_msg_ids == (
        received_msg_ids
    )


def test_fold_keeps_received_msg_ids(monkeypatch):
    monkeypatch.setattr(datasite_watcher_cache, "DEFAULT_CHECKPOINT_EVENT_THRESHOLD", 1)
    ds_manager, do_manager = SyftboxManager.pair_with_mock_drive_service_connection()
    _send_to_ds(do_manager, ds_manager, [get_mock_event(f"{do_manager.email}/a.txt")])

    ds_manager.sync()

    rolling_state = _watcher_cache(ds_manager).rolling_state_per_peer[do_manager.email]
    saved = _rolling_state_on_drive(ds_manager, do_manager.email)
    assert rolling_state.events == []
    assert len(rolling_state.received_msg_ids) == 1
    assert saved.received_msg_ids == rolling_state.received_msg_ids


def test_binary_file_restored_from_checkpoint(tmp_path, monkeypatch):
    monkeypatch.setattr(datasite_watcher_cache, "DEFAULT_CHECKPOINT_EVENT_THRESHOLD", 1)
    ds_manager, do_manager = _pair_on_disk()
    event = get_mock_event(f"{do_manager.email}/image.bin").model_copy(
        update={"content": b"\x00\xff"}
    )
    _send_to_ds(do_manager, ds_manager, [event])
    ds_manager.sync()
    assert _checkpoint_on_drive(ds_manager, do_manager.email) is not None

    restarted = _restart_on_empty_folder(ds_manager, tmp_path)

    restored = restarted.syftbox_folder / event.path_in_syftbox
    assert restored.read_bytes() == b"\x00\xff"


def test_restore_writes_files_in_lowercase_folder(tmp_path, monkeypatch):
    """The DO's events may spell its email in another case. The live event and
    the restore both write the file in the folder of the lowercase email."""
    monkeypatch.setattr(datasite_watcher_cache, "DEFAULT_CHECKPOINT_EVENT_THRESHOLD", 1)
    ds_manager, do_manager = _pair_on_disk()
    event = get_mock_event(f"{do_manager.email.upper()}/result.txt")
    _send_to_ds(do_manager, ds_manager, [event])
    ds_manager.sync()

    restarted = _restart_on_empty_folder(ds_manager, tmp_path)

    assert (restarted.syftbox_folder / do_manager.email / "result.txt").exists()


def test_do_state_saved_under_email_without_case(monkeypatch):
    monkeypatch.setattr(datasite_watcher_cache, "DEFAULT_CHECKPOINT_EVENT_THRESHOLD", 1)
    ds_manager, do_manager = SyftboxManager.pair_with_mock_drive_service_connection(
        email1="Owner@Example.com", use_in_memory_cache=False
    )
    _send_to_ds(do_manager, ds_manager, [get_mock_event("Owner@Example.com/a.txt")])

    ds_manager.sync()

    router = ds_manager._connection_router
    assert router.watcher_peers_with_saved_state() == ["owner@example.com"]


def test_message_with_change_without_content_skipped():
    ds_manager, do_manager = _pair_on_disk()
    bad_message = FileChangeEventsMessageV0(
        events=[
            get_mock_event(f"{do_manager.email}/no_content.txt"),
            get_mock_event(f"{do_manager.email}/beside_bad_change.txt"),
        ]
    )
    # The model refuses a change without content, so only raw bytes carry one.
    # Version 0 has the content inside the JSON.
    data = json.loads(bad_message.model_dump_json())
    data["events"][0]["content"] = None
    do_manager._connection_router.connections.p2p_con.send(
        ds_manager.email,
        bad_message.message_filepath.as_string(),
        compress_data(json.dumps(data).encode("utf-8")),
        MessageKind.FILE_EVENTS,
    )
    _send_to_ds(
        do_manager, ds_manager, [get_mock_event(f"{do_manager.email}/good.txt")]
    )

    with pytest.warns(UserWarning, match="Skipped unreadable outbox message"):
        ds_manager.sync()

    datasite = ds_manager.syftbox_folder / do_manager.email
    assert (datasite / "good.txt").exists()
    assert not (datasite / "beside_bad_change.txt").exists()
    assert not (datasite / "no_content.txt").exists()


def _content_file_names(manager: SyftboxManager, do_email: str) -> set[str]:
    return {
        f.name for f in (_local_copy_folder(manager, do_email) / "content").iterdir()
    }


def test_local_copy_keeps_content_beside_json():
    ds_manager, do_manager = _pair_on_disk()
    event = get_mock_event(f"{do_manager.email}/result.txt")
    _send_to_ds(do_manager, ds_manager, [event])

    ds_manager.sync()

    local_copy = _local_copy_folder(ds_manager, do_manager.email)
    rolling_state = json.loads((local_copy / ROLLING_STATE_JSON_NAME).read_text())
    assert "content" not in rolling_state["events"][0]
    assert (local_copy / "content" / str(event.id)).read_text() == event.content


def test_change_of_same_file_deletes_previous_content():
    ds_manager, do_manager = _pair_on_disk()
    first = get_mock_event(f"{do_manager.email}/result.txt")
    _send_to_ds(do_manager, ds_manager, [first])
    ds_manager.sync()
    second = _changed(first, "second version")
    _send_to_ds(do_manager, ds_manager, [second])

    ds_manager.sync()

    assert _content_file_names(ds_manager, do_manager.email) == {str(second.id)}


def test_fold_leaves_only_checkpoint_content(monkeypatch):
    monkeypatch.setattr(datasite_watcher_cache, "DEFAULT_CHECKPOINT_EVENT_THRESHOLD", 1)
    ds_manager, do_manager = _pair_on_disk()
    _send_to_ds(do_manager, ds_manager, [get_mock_event(f"{do_manager.email}/a.txt")])

    ds_manager.sync()

    local_copy = _local_copy_folder(ds_manager, do_manager.email)
    checkpoint = json.loads((local_copy / CHECKPOINT_JSON_NAME).read_text())
    [file] = checkpoint["files"]
    assert _content_file_names(ds_manager, do_manager.email) == {file["content_id"]}


def test_restore_from_local_copy_deletes_unused_content():
    ds_manager, do_manager = _pair_on_disk()
    event = get_mock_event(f"{do_manager.email}/result.txt")
    _send_to_ds(do_manager, ds_manager, [event])
    ds_manager.sync()
    ds_manager._connection_router.connections.watcher_store_con.reset(do_manager.email)
    left_by_stop = _local_copy_folder(ds_manager, do_manager.email) / "content" / "x"
    left_by_stop.write_bytes(b"content no JSON file points to")

    restarted = _restart_in_folder(ds_manager, ds_manager.syftbox_folder)

    assert not left_by_stop.exists()
    assert (restarted.syftbox_folder / event.path_in_syftbox).exists()


def test_local_copy_missing_content_starts_empty_when_drive_has_none(caplog):
    ds_manager, do_manager = _pair_on_disk()
    event = get_mock_event(f"{do_manager.email}/result.txt")
    _send_to_ds(do_manager, ds_manager, [event])
    ds_manager.sync()
    ds_manager._connection_router.connections.watcher_store_con.reset(do_manager.email)
    local_copy = _local_copy_folder(ds_manager, do_manager.email)
    (local_copy / "content" / str(event.id)).unlink()

    restarted = _restart_in_folder(ds_manager, ds_manager.syftbox_folder)

    restored_state = _watcher_cache(restarted).rolling_state_per_peer[do_manager.email]
    assert restored_state.received_msg_ids == []
    assert "misses 1 content files" in caplog.text


def test_messages_download_to_files_deleted_after_sync(monkeypatch):
    ds_manager, do_manager = _pair_on_disk()
    _send_to_ds(do_manager, ds_manager, [get_mock_event(f"{do_manager.email}/a.txt")])
    p2p = ds_manager._connection_router.connections.p2p_con
    receive = p2p.receive
    downloaded_files = []

    def receive_and_record(*args, **kwargs):
        messages = receive(*args, **kwargs)
        folder = kwargs["download_folder"]
        downloaded_files.extend(folder / m.msg_id for m in messages)
        assert all(f.exists() for f in downloaded_files)
        return messages

    monkeypatch.setattr(p2p, "receive", receive_and_record)

    ds_manager.sync()

    messages_folder = ds_manager.syftbox_folder / CACHE_DIR / WATCHER_MESSAGES_DIR
    [downloaded_file] = downloaded_files
    assert downloaded_file.parent == messages_folder / do_manager.email
    assert not downloaded_file.exists()
    assert (ds_manager.syftbox_folder / do_manager.email / "a.txt").exists()


def test_damaged_drive_archive_leaves_local_copy_as_it_was(tmp_path):
    ds_manager, do_manager = _pair_on_disk()
    event = get_mock_event(f"{do_manager.email}/result.txt")
    _send_to_ds(do_manager, ds_manager, [event])
    ds_manager.sync()
    local_copy = _local_copy_folder(ds_manager, do_manager.email)
    saved_rolling_state = (local_copy / ROLLING_STATE_JSON_NAME).read_bytes()
    damaged_archive_path = tmp_path / "damaged"
    damaged_archive_path.write_bytes(b"damaged")
    ds_manager._connection_router.watcher_upload_rolling_state(
        do_manager.email, damaged_archive_path
    )

    with pytest.raises(tarfile.ReadError):
        _restart_in_folder(ds_manager, ds_manager.syftbox_folder)

    assert (local_copy / ROLLING_STATE_JSON_NAME).read_bytes() == saved_rolling_state
    assert _content_file_names(ds_manager, do_manager.email) == {str(event.id)}


@pytest.mark.parametrize("encryption", [False, True], ids=["plaintext", "encrypted"])
def test_sync_parses_no_content_into_memory(encryption, monkeypatch):
    ds_manager, do_manager = SyftboxManager.pair_with_mock_drive_service_connection(
        use_in_memory_cache=False, encryption=encryption
    )
    content = os.urandom(LARGE_FILE_SIZE)
    event = FileChangeEvent(
        id=uuid.uuid4(),
        path_in_datasite="large.bin",
        datasite_email=do_manager.email,
        content=content,
        new_hash=get_event_hash_from_content(content),
        submitted_timestamp=time.time(),
        timestamp=time.time(),
    )
    _send_to_ds(do_manager, ds_manager, [event])
    watcher_store = ds_manager._connection_router.connections.watcher_store_con
    monkeypatch.setattr(watcher_store, "put_rolling_state", upload_without_keeping)

    tracemalloc.start()
    try:
        ds_manager.sync()
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    # The message is in memory once, and once more while it is decrypted.
    message_copies = 2 if encryption else 1
    assert peak < (message_copies + 0.5) * LARGE_FILE_SIZE
    received_path = ds_manager.syftbox_folder / do_manager.email / "large.bin"
    assert received_path.read_bytes() == content


def _raise_disk_full(*args, **kwargs):
    raise OSError(errno.ENOSPC, "No space left on device")


def test_disk_error_keeps_message_for_next_sync(monkeypatch):
    ds_manager, do_manager = _pair_on_disk()
    event = get_mock_event(f"{do_manager.email}/a.txt")
    _send_to_ds(do_manager, ds_manager, [event])
    monkeypatch.setattr(CheckpointStateFolder, "write_content", _raise_disk_full)

    with pytest.raises(OSError):
        ds_manager.sync()
    monkeypatch.undo()
    ds_manager.sync()

    received_path = ds_manager.syftbox_folder / do_manager.email / "a.txt"
    assert received_path.read_text() == event.content


def test_event_received_twice_keeps_content():
    ds_manager, do_manager = _pair_on_disk()
    event = get_mock_event(f"{do_manager.email}/result.txt")
    _send_to_ds(do_manager, ds_manager, [event])
    ds_manager.sync()
    _send_to_ds(do_manager, ds_manager, [event])

    ds_manager.sync()

    assert _content_file_names(ds_manager, do_manager.email) == {str(event.id)}
    received_path = ds_manager.syftbox_folder / do_manager.email / "result.txt"
    assert received_path.read_text() == event.content

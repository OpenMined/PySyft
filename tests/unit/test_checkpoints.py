"""
Unit tests for checkpoint functionality.

Tests checkpoint creation, restore, threshold-based creation,
compacting (with merges, overwrites, deletions), deduplication,
and checkpoint methods.
"""

import time
from pathlib import Path
from uuid import uuid4

import pytest
from googleapiclient.errors import HttpError

from syft.sync.connections.drive.drive_owner_store import DriveOwnerStoreConnection
from syft.migrations import own_state_registry
from syft.sync.checkpoints.checkpoint import (
    CHECKPOINT_CANONICAL_NAME,
    CHECKPOINT_FILENAME_PREFIX,
    INCREMENTAL_CHECKPOINT_PREFIX,
    Checkpoint,
    IncrementalCheckpoint,
)
from syft.sync.checkpoints.rolling_state import (
    ROLLING_STATE_CANONICAL_NAME,
    RollingState,
)
from syft.sync.connections.drive.gdrive_client import GDriveClient
from syft.sync.connections.drive.mock_drive_service import (
    http_error,
    pair_with_mock_service,
)
from syft.sync.events.file_change_event import FileChangeEvent
from syft.sync.syftbox_manager import SyftboxManager
from syft.sync.sync import datasite_owner_syncer
from tests.unit.utils import fail_next_listing, get_mock_event


def test_checkpoint_create_and_restore():
    """Test that checkpoints can be created and restored."""
    ds_manager, do_manager = SyftboxManager.pair_with_mock_drive_service_connection(
        use_in_memory_cache=True
    )
    do_manager.datasite_owner_syncer.perm_context.open(".").grant_write_access(
        ds_manager.email
    )

    do_email = do_manager.email

    # Send some file changes to build state (path format: email/filename)
    ds_manager._send_file_change(f"{do_email}/test1.txt", "Content 1")
    ds_manager._send_file_change(f"{do_email}/test2.txt", "Content 2")
    do_manager.sync(auto_checkpoint=False)

    # Verify files are in cache
    do_cache = do_manager.datasite_owner_syncer.event_cache
    assert len(do_cache.file_hashes) == 2

    # Create checkpoint
    checkpoint = do_manager.create_checkpoint()

    assert checkpoint is not None
    assert len(checkpoint.files) == 2
    assert checkpoint.email == do_manager.email

    # Verify checkpoint is stored
    assert do_manager._connection_router.get_latest_checkpoint() is not None

    # Get latest checkpoint
    latest_checkpoint = do_manager._connection_router.get_latest_checkpoint()
    assert latest_checkpoint is not None
    assert latest_checkpoint.timestamp == checkpoint.timestamp


def test_checkpoint_should_create():
    """Test should_create_checkpoint logic."""
    ds_manager, do_manager = SyftboxManager.pair_with_mock_drive_service_connection(
        use_in_memory_cache=True
    )
    do_manager.datasite_owner_syncer.perm_context.open(".").grant_write_access(
        ds_manager.email
    )

    do_email = do_manager.email

    # No events - should not create checkpoint with low threshold
    assert not do_manager.should_create_checkpoint(threshold=1)

    # Send file changes
    for i in range(5):
        ds_manager._send_file_change(f"{do_email}/test{i}.txt", f"Content {i}")
    do_manager.sync(auto_checkpoint=False)

    # Now we have 5 events - check thresholds
    assert do_manager.should_create_checkpoint(threshold=3)
    assert do_manager.should_create_checkpoint(threshold=5)
    assert not do_manager.should_create_checkpoint(threshold=10)


def test_checkpoint_try_create():
    """Test try_create_checkpoint only creates when threshold exceeded."""
    ds_manager, do_manager = SyftboxManager.pair_with_mock_drive_service_connection(
        use_in_memory_cache=True
    )
    do_manager.datasite_owner_syncer.perm_context.open(".").grant_write_access(
        ds_manager.email
    )

    do_email = do_manager.email

    # Send 3 file changes
    for i in range(3):
        ds_manager._send_file_change(f"{do_email}/test{i}.txt", f"Content {i}")
    do_manager.sync(auto_checkpoint=False)

    # With high threshold, should not create
    result = do_manager.try_create_checkpoint(threshold=10)
    assert result is None

    assert do_manager._connection_router.get_incremental_checkpoint_count() == 0

    # With low threshold, should create incremental checkpoint
    result = do_manager.try_create_checkpoint(threshold=2)
    assert result is not None
    assert do_manager._connection_router.get_incremental_checkpoint_count() == 1


def test_checkpoint_restore_on_sync():
    """Test that sync uses checkpoint for initial state restore."""
    ds_manager, do_manager = SyftboxManager.pair_with_mock_drive_service_connection(
        use_in_memory_cache=True,
    )
    do_manager.datasite_owner_syncer.perm_context.open(".").grant_write_access(
        ds_manager.email
    )

    do_email = do_manager.email

    # Send file changes and create initial state (path format: email/filename)
    ds_manager._send_file_change(f"{do_email}/test1.txt", "Content 1")
    ds_manager._send_file_change(f"{do_email}/test2.txt", "Content 2")
    do_manager.sync(auto_checkpoint=False)

    # Create checkpoint
    checkpoint = do_manager.create_checkpoint()
    assert len(checkpoint.files) == 2

    # Clear cache to simulate fresh login
    do_manager.datasite_owner_syncer.event_cache.clear_cache()
    do_manager.datasite_owner_syncer.initial_sync_done = False

    # Sync should restore from checkpoint
    do_manager.sync(auto_checkpoint=False)

    # Verify state was restored
    do_cache = do_manager.datasite_owner_syncer.event_cache
    assert len(do_cache.file_hashes) == 2


def test_checkpoint_events_since(monkeypatch):
    """Test getting events since checkpoint timestamp."""
    # At 1 the event log is not written.
    monkeypatch.setattr(
        datasite_owner_syncer, "DEFAULT_ROLLING_STATE_UPLOAD_THRESHOLD", 2
    )
    ds_manager, do_manager = SyftboxManager.pair_with_mock_drive_service_connection(
        use_in_memory_cache=True,
    )
    do_manager.datasite_owner_syncer.perm_context.open(".").grant_write_access(
        ds_manager.email
    )

    do_email = do_manager.email

    # Send initial files and sync (path format: email/filename)
    ds_manager._send_file_change(f"{do_email}/test1.txt", "Content 1")
    do_manager.sync(auto_checkpoint=False)

    # Create checkpoint
    checkpoint = do_manager.create_checkpoint()

    # Send more files after checkpoint
    ds_manager._send_file_change(f"{do_email}/test2.txt", "Content 2")
    ds_manager._send_file_change(f"{do_email}/test3.txt", "Content 3")
    do_manager.sync(auto_checkpoint=False)

    # Count events since checkpoint
    events_count = do_manager._connection_router.get_events_count_since_checkpoint(
        checkpoint.last_event_timestamp
    )
    # Should have 2 new events (test2.txt and test3.txt)
    assert events_count >= 2

    # Get events since checkpoint
    events_messages = do_manager._connection_router.get_events_messages_since_timestamp(
        checkpoint.last_event_timestamp
    )
    assert len(events_messages) >= 1


def test_checkpoint_excludes_datasets():
    """Test that checkpoints do not include files under syft_datasets folder."""
    ds_manager, do_manager = SyftboxManager.pair_with_mock_drive_service_connection(
        use_in_memory_cache=True
    )
    do_manager.datasite_owner_syncer.perm_context.open(".").grant_write_access(
        ds_manager.email
    )

    do_email = do_manager.email

    # Send regular file changes
    ds_manager._send_file_change(
        f"{do_email}/public/regular_file.txt", "Regular content"
    )
    ds_manager._send_file_change(
        f"{do_email}/public/another_file.txt", "Another content"
    )
    do_manager.sync(auto_checkpoint=False)

    # Manually write dataset files directly to the file_connection
    # to simulate dataset files in the syft_datasets folder
    do_cache = do_manager.datasite_owner_syncer.event_cache
    do_cache.file_connection.write_file(
        "public/syft_datasets/my_dataset/data.csv", "dataset,content\n1,2"
    )
    do_cache.file_connection.write_file(
        "public/syft_datasets/my_dataset/metadata.json", '{"name": "test"}'
    )

    # Verify regular files are in cache (from events)
    assert len(do_cache.file_hashes) == 2

    # Create checkpoint
    checkpoint = do_manager.create_checkpoint()

    # Verify checkpoint only contains regular files, NOT dataset files
    assert checkpoint is not None
    checkpoint_paths = [f.path for f in checkpoint.files]

    # Should have 2 regular files
    assert len(checkpoint.files) == 2

    # Regular files should be in checkpoint
    assert any("regular_file.txt" in p for p in checkpoint_paths)
    assert any("another_file.txt" in p for p in checkpoint_paths)

    # Dataset files should NOT be in checkpoint
    assert not any("syft_datasets" in p for p in checkpoint_paths)
    assert not any("data.csv" in p for p in checkpoint_paths)
    assert not any("metadata.json" in p for p in checkpoint_paths)


def test_compact_with_existing_full_checkpoint():
    """Test that compacting merges existing full checkpoint with incremental checkpoints."""
    ds_manager, do_manager = SyftboxManager.pair_with_mock_drive_service_connection(
        use_in_memory_cache=True,
    )
    do_manager.datasite_owner_syncer.perm_context.open(".").grant_write_access(
        ds_manager.email
    )

    do_email = do_manager.email

    # Step 1: Create initial files and make a full checkpoint
    ds_manager._send_file_change(f"{do_email}/file1.txt", "content1")
    ds_manager._send_file_change(f"{do_email}/file2.txt", "content2")
    do_manager.sync(auto_checkpoint=False)

    # Create full checkpoint (contains file1 and file2)
    full_checkpoint = do_manager.create_checkpoint()
    assert len(full_checkpoint.files) == 2
    assert do_manager._connection_router.get_latest_checkpoint() is not None

    # Step 2: Create new files and make incremental checkpoints
    # Send 3 new files (file3, file4, file5)
    ds_manager._send_file_change(f"{do_email}/file3.txt", "content3")
    ds_manager._send_file_change(f"{do_email}/file4.txt", "content4")
    ds_manager._send_file_change(f"{do_email}/file5.txt", "content5")
    do_manager.sync(auto_checkpoint=False)

    # Create first incremental checkpoint (should have 3 files)
    do_manager.try_create_checkpoint(threshold=3)
    assert do_manager._connection_router.get_incremental_checkpoint_count() == 1

    # Send 3 more files (file6, file7, file8)
    ds_manager._send_file_change(f"{do_email}/file6.txt", "content6")
    ds_manager._send_file_change(f"{do_email}/file7.txt", "content7")
    ds_manager._send_file_change(f"{do_email}/file8.txt", "content8")
    do_manager.sync(auto_checkpoint=False)

    # Create second incremental checkpoint
    do_manager.try_create_checkpoint(threshold=3)
    assert do_manager._connection_router.get_incremental_checkpoint_count() == 2

    # Step 3: Manually call compact_checkpoints
    # This should merge:
    # - Full checkpoint (file1, file2)
    # - Incremental checkpoint #1 (file3, file4, file5)
    # - Incremental checkpoint #2 (file6, file7, file8)
    # = New full checkpoint with all 8 files
    compacted = do_manager.datasite_owner_syncer.compact_checkpoints()

    # Verify compacted checkpoint has all 8 files
    assert len(compacted.files) == 8
    checkpoint_paths = {f.path for f in compacted.files}

    # All files should be present (paths don't include email prefix in checkpoint)
    assert "file1.txt" in checkpoint_paths
    assert "file2.txt" in checkpoint_paths
    assert "file3.txt" in checkpoint_paths
    assert "file4.txt" in checkpoint_paths
    assert "file5.txt" in checkpoint_paths
    assert "file6.txt" in checkpoint_paths
    assert "file7.txt" in checkpoint_paths
    assert "file8.txt" in checkpoint_paths

    # Verify incremental checkpoints are deleted
    assert do_manager._connection_router.get_incremental_checkpoint_count() == 0

    # Verify full checkpoint is updated
    assert do_manager._connection_router.get_latest_checkpoint() is not None


def test_compact_with_no_existing_full_checkpoint():
    """Test that compacting works when there's no existing full checkpoint."""
    ds_manager, do_manager = SyftboxManager.pair_with_mock_drive_service_connection(
        use_in_memory_cache=True,
    )
    do_manager.datasite_owner_syncer.perm_context.open(".").grant_write_access(
        ds_manager.email
    )

    do_email = do_manager.email

    # Create incremental checkpoints WITHOUT a full checkpoint first
    # First incremental checkpoint
    ds_manager._send_file_change(f"{do_email}/file1.txt", "content1")
    ds_manager._send_file_change(f"{do_email}/file2.txt", "content2")
    do_manager.sync(auto_checkpoint=False)
    do_manager.try_create_checkpoint(threshold=2)
    assert do_manager._connection_router.get_incremental_checkpoint_count() == 1

    # Second incremental checkpoint
    ds_manager._send_file_change(f"{do_email}/file3.txt", "content3")
    ds_manager._send_file_change(f"{do_email}/file4.txt", "content4")
    do_manager.sync(auto_checkpoint=False)
    do_manager.try_create_checkpoint(threshold=2)
    assert do_manager._connection_router.get_incremental_checkpoint_count() == 2

    # Compact (without existing full checkpoint)
    compacted = do_manager.datasite_owner_syncer.compact_checkpoints()

    # Verify compacted checkpoint has all 4 files
    assert len(compacted.files) == 4
    checkpoint_paths = {f.path for f in compacted.files}
    assert "file1.txt" in checkpoint_paths
    assert "file2.txt" in checkpoint_paths
    assert "file3.txt" in checkpoint_paths
    assert "file4.txt" in checkpoint_paths

    # Verify incremental checkpoints are deleted
    assert do_manager._connection_router.get_incremental_checkpoint_count() == 0


def test_incremental_checkpoint_deduplication():
    """Test that incremental checkpoint deduplicates events by path."""
    _, do_manager = SyftboxManager.pair_with_mock_drive_service_connection(
        use_in_memory_cache=True,
    )

    do_email = do_manager.email

    # Manually build rolling state with duplicate paths (bypasses hash conflict check)
    rs = RollingState(
        email=do_email,
        base_checkpoint_timestamp=0.0,
    )

    event1 = get_mock_event(f"{do_email}/changing.txt")
    event1.content = "version1"
    rs.add_event(event1)

    event2 = get_mock_event(f"{do_email}/changing.txt")
    event2.content = "version2"
    rs.add_event(event2)

    event3 = get_mock_event(f"{do_email}/changing.txt")
    event3.content = "version3"
    rs.add_event(event3)

    stable_event = get_mock_event(f"{do_email}/stable.txt")
    stable_event.content = "stable_content"
    rs.add_event(stable_event)

    # Rolling state should have 2 events (deduplicated at add time)
    assert rs.event_count == 2

    # Inject rolling state into the syncer and create incremental checkpoint
    do_manager.datasite_owner_syncer._rolling_state = rs
    inc_cp = do_manager.datasite_owner_syncer.create_incremental_checkpoint()

    # Should only have 2 events (1 for changing.txt latest, 1 for stable.txt)
    assert inc_cp.event_count == 2

    # The changing.txt event should have the latest content
    changing_events = [
        e for e in inc_cp.events if "changing.txt" in str(e.path_in_datasite)
    ]
    assert len(changing_events) == 1
    assert changing_events[0].content == "version3"


def test_compact_with_file_overwrites_across_incrementals():
    """Test compacting where the same file is modified across incremental checkpoints."""
    ds_manager, do_manager = SyftboxManager.pair_with_mock_drive_service_connection(
        use_in_memory_cache=True,
    )
    do_manager.datasite_owner_syncer.perm_context.open(".").grant_write_access(
        ds_manager.email
    )

    do_email = do_manager.email

    # Create full checkpoint with file1
    ds_manager._send_file_change(f"{do_email}/file1.txt", "original")
    do_manager.sync(auto_checkpoint=False)
    do_manager.create_checkpoint()

    # Manually construct incremental #1: modify file1 + add file2
    inc1_events = [
        FileChangeEvent(
            id=uuid4(),
            path_in_datasite=Path("file1.txt"),
            datasite_email=do_email,
            content="modified_v2",
            old_hash=None,
            new_hash="hash_v2",
            is_deleted=False,
            submitted_timestamp=time.time(),
            timestamp=time.time(),
        ),
        FileChangeEvent(
            id=uuid4(),
            path_in_datasite=Path("file2.txt"),
            datasite_email=do_email,
            content="content2",
            old_hash=None,
            new_hash="hash_file2",
            is_deleted=False,
            submitted_timestamp=time.time(),
            timestamp=time.time(),
        ),
    ]
    inc_cp1 = IncrementalCheckpoint(
        email=do_email,
        sequence_number=1,
        events=inc1_events,
    )
    do_manager._connection_router.upload_incremental_checkpoint(inc_cp1)

    # Manually construct incremental #2: modify file1 again
    inc2_events = [
        FileChangeEvent(
            id=uuid4(),
            path_in_datasite=Path("file1.txt"),
            datasite_email=do_email,
            content="modified_v3",
            old_hash="hash_v2",
            new_hash="hash_v3",
            is_deleted=False,
            submitted_timestamp=time.time(),
            timestamp=time.time(),
        ),
    ]
    inc_cp2 = IncrementalCheckpoint(
        email=do_email,
        sequence_number=2,
        events=inc2_events,
    )
    do_manager._connection_router.upload_incremental_checkpoint(inc_cp2)

    assert do_manager._connection_router.get_incremental_checkpoint_count() == 2

    # Compact
    compacted = do_manager.datasite_owner_syncer.compact_checkpoints()

    # Should have 2 files: file1 (latest version) and file2
    assert len(compacted.files) == 2
    file1 = next(f for f in compacted.files if f.path == "file1.txt")
    assert file1.content == b"modified_v3"


def test_compact_with_file_deletions():
    """Test compacting excludes files marked as deleted in incremental checkpoints."""
    ds_manager, do_manager = SyftboxManager.pair_with_mock_drive_service_connection(
        use_in_memory_cache=True,
    )
    do_manager.datasite_owner_syncer.perm_context.open(".").grant_write_access(
        ds_manager.email
    )

    do_email = do_manager.email

    # Create full checkpoint with file1 and file2
    ds_manager._send_file_change(f"{do_email}/file1.txt", "content1")
    ds_manager._send_file_change(f"{do_email}/file2.txt", "content2")
    do_manager.sync(auto_checkpoint=False)
    do_manager.create_checkpoint()

    # Incremental #1: add file3
    ds_manager._send_file_change(f"{do_email}/file3.txt", "content3")
    do_manager.sync(auto_checkpoint=False)
    do_manager.try_create_checkpoint(threshold=1)

    # Manually create incremental #2 with a deletion event for file1
    deletion_event = FileChangeEvent(
        id=uuid4(),
        path_in_datasite=Path("file1.txt"),
        datasite_email=do_email,
        content=None,
        old_hash="some_hash",
        new_hash=None,
        is_deleted=True,
        submitted_timestamp=time.time(),
        timestamp=time.time(),
    )
    inc_cp = IncrementalCheckpoint(
        email=do_email,
        sequence_number=do_manager._connection_router.get_next_incremental_sequence_number(),
        events=[deletion_event],
    )
    do_manager._connection_router.upload_incremental_checkpoint(inc_cp)

    # Compact
    compacted = do_manager.datasite_owner_syncer.compact_checkpoints()

    # Should have 2 files: file2 and file3 (file1 was deleted)
    checkpoint_paths = {f.path for f in compacted.files}
    assert "file1.txt" not in checkpoint_paths
    assert "file2.txt" in checkpoint_paths
    assert "file3.txt" in checkpoint_paths
    assert len(compacted.files) == 2


def test_try_create_checkpoint_triggers_compacting():
    """Test that try_create_checkpoint triggers compacting when both thresholds are met."""
    ds_manager, do_manager = SyftboxManager.pair_with_mock_drive_service_connection(
        use_in_memory_cache=True,
    )
    do_manager.datasite_owner_syncer.perm_context.open(".").grant_write_access(
        ds_manager.email
    )

    do_email = do_manager.email
    syncer = do_manager.datasite_owner_syncer

    # Create 2 incremental checkpoints (use high compacting_threshold to prevent early compacting)
    for batch in range(2):
        for i in range(3):
            ds_manager._send_file_change(
                f"{do_email}/batch{batch}_file{i}.txt", f"content_{batch}_{i}"
            )
        do_manager.sync(auto_checkpoint=False)
        syncer.try_create_checkpoint(threshold=3, compacting_threshold=999)

    assert do_manager._connection_router.get_incremental_checkpoint_count() == 2
    assert do_manager._connection_router.get_latest_checkpoint() is None

    # Now send more events and call try_create_checkpoint with low compacting threshold
    for i in range(3):
        ds_manager._send_file_change(f"{do_email}/batch2_file{i}.txt", f"content_2_{i}")
    do_manager.sync(auto_checkpoint=False)

    # This should create incremental #3 AND trigger compacting (threshold=3, compacting=3)
    result = syncer.try_create_checkpoint(threshold=3, compacting_threshold=3)

    # Result should be a full Checkpoint (from compacting), not IncrementalCheckpoint
    assert isinstance(result, Checkpoint)

    # All incrementals should be deleted, full checkpoint created
    assert do_manager._connection_router.get_incremental_checkpoint_count() == 0
    assert do_manager._connection_router.get_latest_checkpoint() is not None
    assert len(result.files) == 9  # 3 batches × 3 files


def test_local_do_changes_end_up_in_incremental_checkpoint():
    """Regression test: local DO file changes must flow into rolling state
    and then into incremental checkpoints.

    Without the fix in process_local_changes, local events only went to the
    GDrive event log but never reached rolling state → never in checkpoints.
    A new client doing initial sync would miss them permanently.
    """
    _, do_manager = SyftboxManager.pair_with_mock_drive_service_connection(
        use_in_memory_cache=False
    )

    # Make local DO changes (direct filesystem writes, not via _send_file_change)
    for i in range(3):
        f = do_manager.syftbox_folder / do_manager.email / f"local_{i}.txt"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(f"local content {i}")

    # Force checkpoint with threshold=1
    do_manager.sync(auto_checkpoint=True, checkpoint_threshold=1)

    # An incremental checkpoint should have been created from local changes
    incremental_cps = do_manager._connection_router.get_all_incremental_checkpoints()
    assert len(incremental_cps) >= 1, (
        "No incremental checkpoint created. Local DO events never reached "
        "rolling state, so should_create_checkpoint never fired."
    )

    # Local file paths must appear in at least one incremental checkpoint
    paths_in_checkpoints = set()
    for cp in incremental_cps:
        for event in cp.events:
            paths_in_checkpoints.add(str(event.path_in_datasite))

    for i in range(3):
        assert f"local_{i}.txt" in paths_in_checkpoints, (
            f"local_{i}.txt missing from incremental checkpoints. "
            f"process_local_changes did not add it to rolling state."
        )


def test_no_owner_state_written_when_disabled():
    """With persist_owner_state=False, no owner-only state reaches the drive.

    Owner-only means read back by nobody but this datasite: the append-only
    event log, the rolling state and the checkpoints. The second half is the
    point of the flag - dropping that state must not cost correctness, so the
    peer still has to see every change.
    """
    ds_manager, do_manager = SyftboxManager.pair_with_mock_drive_service_connection(
        use_in_memory_cache=False,
        persist_owner_state=False,
    )
    do_manager.datasite_owner_syncer.perm_context.open(".").grant_write_access(
        ds_manager.email
    )

    do_email = do_manager.email

    # The DO's own local changes take a separate path into the event log.
    local_file = do_manager.syftbox_folder / do_email / "local.txt"
    local_file.parent.mkdir(parents=True, exist_ok=True)
    local_file.write_text("local content")

    # Sync well past both thresholds, on the same code path a real client takes.
    for i in range(6):
        ds_manager._send_file_change(f"{do_email}/test{i}.txt", f"Content {i}")
        do_manager.sync(auto_checkpoint=True, checkpoint_threshold=1)

    router = do_manager._connection_router
    assert router.get_latest_checkpoint() is None
    assert router.get_all_incremental_checkpoints() == []
    assert router.get_rolling_state() is None
    # The append-only event log is owner-only too, so it stays empty.
    assert router.owner_get_all_accepted_event_file_ids() == []

    # No local rolling state file either.
    rolling_state_path = (
        do_manager.datasite_owner_syncer.syftbox_folder
        / ".cache"
        / "rolling_state.json"
    )
    assert not rolling_state_path.exists()

    # Asking for a checkpoint by hand fails loudly rather than writing one.
    with pytest.raises(ValueError, match="persist_owner_state"):
        do_manager.create_checkpoint()
    with pytest.raises(ValueError, match="persist_owner_state"):
        do_manager.try_create_checkpoint(threshold=1)

    # Sync still works: the DO holds every file and the DS receives them back
    # through the outbox, which is peer-facing and so unaffected.
    do_cache = do_manager.datasite_owner_syncer.event_cache
    do_paths = {str(path) for path in do_cache.file_hashes}
    assert {"local.txt"} | {f"test{i}.txt" for i in range(6)} <= do_paths

    ds_manager.sync()
    ds_cache = ds_manager.datasite_watcher_syncer.datasite_watcher_cache
    rolling_state = ds_cache.rolling_state_per_peer[do_manager.email]
    ds_paths = {str(event.path_in_datasite) for event in rolling_state.events}
    for i in range(6):
        assert f"test{i}.txt" in ds_paths


def test_disabled_owner_state_does_not_restore():
    """A datasite that persists no owner state comes back empty, by design.

    This is the behaviour an enclave wants: its keypair is ephemeral, so
    restoring a previous boot's state does not fit the security model. The
    restore path must not silently fall back to replaying the event log.
    """
    ds_manager, do_manager = SyftboxManager.pair_with_mock_drive_service_connection(
        use_in_memory_cache=True,
        persist_owner_state=False,
    )
    do_manager.datasite_owner_syncer.perm_context.open(".").grant_write_access(
        ds_manager.email
    )

    do_email = do_manager.email
    ds_manager._send_file_change(f"{do_email}/test1.txt", "Content 1")
    ds_manager._send_file_change(f"{do_email}/test2.txt", "Content 2")
    do_manager.sync()
    assert len(do_manager.datasite_owner_syncer.event_cache.file_hashes) == 2

    # Simulate a fresh boot: local cache gone, nothing durable behind it.
    do_manager.datasite_owner_syncer.event_cache.clear_cache()
    do_manager.datasite_owner_syncer.initial_sync_done = False

    # No event download should be attempted at all.
    downloads = 0
    syncer = do_manager.datasite_owner_syncer
    original = syncer.download_events_message_by_id_with_connection

    def counted(event_id):
        nonlocal downloads
        downloads += 1
        return original(event_id)

    syncer.download_events_message_by_id_with_connection = counted

    do_manager.sync()

    assert downloads == 0
    assert len(syncer.event_cache.file_hashes) == 0


def test_owner_state_is_written_by_default():
    """The inverse of the flag: by default the owner-only state is all there.

    Asserted on the backend rather than on a restored cache, because what the
    flag controls is what gets written - the testing config runs with
    write_files=False, so a restored cache is not a sound signal here.
    """
    ds_manager, do_manager = SyftboxManager.pair_with_mock_drive_service_connection(
        use_in_memory_cache=True,
    )
    do_manager.datasite_owner_syncer.perm_context.open(".").grant_write_access(
        ds_manager.email
    )

    do_email = do_manager.email
    ds_manager._send_file_change(f"{do_email}/test1.txt", "Content 1")
    ds_manager._send_file_change(f"{do_email}/test2.txt", "Content 2")
    do_manager.sync(auto_checkpoint=False)

    router = do_manager._connection_router
    assert do_manager._get_all_accepted_events_do() != []
    assert router.get_rolling_state() is not None
    assert do_manager.datasite_owner_syncer._rolling_state is not None


def test_latest_checkpoint_read_retries_drive_error(monkeypatch):
    do_cached_client, _ = pair_with_mock_service("do@example.com", "ds@example.com")
    store = DriveOwnerStoreConnection(do_cached_client)
    store.put_checkpoint("checkpoint_1.0.tar.gz", b"full")

    fail_next_listing(monkeypatch, CHECKPOINT_FILENAME_PREFIX)
    assert store.latest_checkpoint() == b"full"


def test_incremental_count_retries_drive_error(monkeypatch):
    do_cached_client, _ = pair_with_mock_service("do@example.com", "ds@example.com")
    store = DriveOwnerStoreConnection(do_cached_client)
    store.put_incremental("incremental_checkpoint_1_1.0.tar.gz", b"inc")

    fail_next_listing(monkeypatch, INCREMENTAL_CHECKPOINT_PREFIX)
    assert store.incremental_count() == 1


def test_latest_checkpoint_download_error_raises(monkeypatch):
    do_cached_client, _ = pair_with_mock_service("do@example.com", "ds@example.com")
    store = DriveOwnerStoreConnection(do_cached_client)
    store.put_checkpoint("checkpoint_1.0.tar.gz", b"full")

    def forbidden(self, file_id: str) -> bytes:
        raise http_error(403, "cannotDownloadFile", "The file cannot be downloaded")

    monkeypatch.setattr(GDriveClient, "download_file", forbidden)
    with pytest.raises(HttpError):
        store.latest_checkpoint()


def _file_event(do_email: str, path: str, content: str) -> FileChangeEvent:
    return FileChangeEvent(
        id=uuid4(),
        path_in_datasite=Path(path),
        datasite_email=do_email,
        content=content,
        old_hash=None,
        new_hash=f"hash_{content}",
        is_deleted=False,
        submitted_timestamp=time.time(),
        timestamp=time.time(),
    )


def test_incremental_left_after_compaction_does_not_revert_a_file():
    """A delete that fails after compaction leaves a merged incremental on the
    backend. Restore and the next compaction must not apply it again."""
    _, do_manager = SyftboxManager.pair_with_mock_drive_service_connection(
        use_in_memory_cache=True,
    )
    do_email = do_manager.email
    router = do_manager._connection_router
    syncer = do_manager.datasite_owner_syncer
    older = IncrementalCheckpoint(
        email=do_email,
        sequence_number=1,
        events=[_file_event(do_email, "file1.txt", "v1")],
    )
    newer = IncrementalCheckpoint(
        email=do_email,
        sequence_number=2,
        events=[_file_event(do_email, "file1.txt", "v2")],
    )
    router.upload_incremental_checkpoint(older)
    router.upload_incremental_checkpoint(newer)
    syncer.compact_checkpoints()
    # The delete of the older incremental failed: it is still on the backend.
    router.upload_incremental_checkpoint(older)

    syncer.event_cache.clear_cache()
    syncer.initial_sync_done = False
    do_manager.sync(auto_checkpoint=False)
    assert syncer.event_cache.file_connection.read_file("file1.txt") == b"v2"

    compacted = syncer.compact_checkpoints()
    [file1] = [f for f in compacted.files if f.path == "file1.txt"]
    assert file1.content == b"v2"


def test_checkpoint_of_later_version_refused():
    latest = own_state_registry.latest_version(CHECKPOINT_CANONICAL_NAME)
    later_version = str(int(latest) + 1)
    checkpoint = Checkpoint(email="do@example.com", version=later_version)

    with pytest.raises(ValueError, match=f"version {later_version}"):
        Checkpoint.from_compressed_data(checkpoint.as_compressed_data())


def test_rolling_state_of_later_version_refused():
    latest = own_state_registry.latest_version(ROLLING_STATE_CANONICAL_NAME)
    later_version = str(int(latest) + 1)
    state = RollingState(
        email="do@example.com", base_checkpoint_timestamp=0.0, version=later_version
    )

    with pytest.raises(ValueError, match=f"version {later_version}"):
        RollingState.from_compressed_data(state.as_compressed_data())


def test_checkpoint_with_change_without_content_raises():
    checkpoint = Checkpoint(email="do@example.com")
    change = get_mock_event("do@example.com/a.txt").model_copy(update={"content": None})

    with pytest.raises(ValueError, match="no content or no hash"):
        checkpoint.with_events([change])

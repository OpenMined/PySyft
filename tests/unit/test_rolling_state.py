"""Tests for RollingStateV1 functionality.

Tests verify that:
1. RollingStateV1 is uploaded and retrieved correctly
2. RollingStateV1 can be deleted
3. Uploading replaces existing rolling state
"""

import time

import pytest
from googleapiclient.errors import HttpError

from syft.sync.connections.drive.drive_owner_store import DriveOwnerStoreConnection
from syft.sync.checkpoints.rolling_state import (
    ROLLING_STATE_FILENAME_PREFIX,
    RollingStateV1,
)
from syft.sync.connections.drive.gdrive_client import GDriveClient
from syft.sync.connections.drive.mock_drive_service import (
    MockListRequest,
    http_error,
    pair_with_mock_service,
)
from syft.sync.syftbox_manager import SyftboxManager
from syft.sync.sync.constants import CACHE_DIR, ROLLING_STATE_FILENAME
from syft.sync.connections.exceptions import ConnectionUnavailableError
from tests.unit.utils import fail_next_listing, get_mock_event


def test_upload_and_get_rolling_state():
    """Test uploading and retrieving rolling state from store."""
    _, do_manager = SyftboxManager.pair_with_mock_drive_service_connection()

    # Create a rolling state
    rs = RollingStateV1(
        email=do_manager.email,
        base_checkpoint_timestamp=time.time(),
    )
    event = get_mock_event(f"{do_manager.email}/file1.txt")
    rs.add_event(event)

    # Upload
    do_manager._connection_router.upload_rolling_state(rs)

    # Retrieve
    retrieved = do_manager._connection_router.get_rolling_state()
    assert retrieved is not None
    assert retrieved.email == rs.email
    assert retrieved.event_count == rs.event_count


def test_delete_rolling_state():
    """Test deleting rolling state from store."""
    _, do_manager = SyftboxManager.pair_with_mock_drive_service_connection()

    # Create and upload a rolling state
    rs = RollingStateV1(
        email=do_manager.email,
        base_checkpoint_timestamp=time.time(),
    )
    do_manager._connection_router.upload_rolling_state(rs)

    # Verify it exists
    assert do_manager._connection_router.get_rolling_state() is not None

    # Delete
    do_manager._connection_router.delete_rolling_state()

    # Verify it's gone
    assert do_manager._connection_router.get_rolling_state() is None


def test_upload_replaces_existing_rolling_state():
    """Test that uploading rolling state replaces existing one."""
    _, do_manager = SyftboxManager.pair_with_mock_drive_service_connection()

    # Create and upload first rolling state
    rs1 = RollingStateV1(
        email=do_manager.email,
        base_checkpoint_timestamp=1000.0,
    )
    do_manager._connection_router.upload_rolling_state(rs1)

    # Create and upload second rolling state
    rs2 = RollingStateV1(
        email=do_manager.email,
        base_checkpoint_timestamp=2000.0,
    )
    do_manager._connection_router.upload_rolling_state(rs2)

    # Verify only one exists and it's the second one
    retrieved = do_manager._connection_router.get_rolling_state()
    assert retrieved is not None
    assert retrieved.base_checkpoint_timestamp == 2000.0


def test_rolling_state_created_after_checkpoint():
    """Test that rolling state is accumulated after checkpoint creation."""
    ds_manager, do_manager = SyftboxManager.pair_with_mock_drive_service_connection()
    do_manager.datasite_owner_syncer.perm_context.open(".").grant_write_access(
        ds_manager.email
    )

    # Send some events
    ds_manager._send_file_change(f"{do_manager.email}/file1.txt", "content1")
    ds_manager._send_file_change(f"{do_manager.email}/file2.txt", "content2")

    # DO syncs and creates checkpoint
    do_manager.sync(auto_checkpoint=False)
    do_manager.create_checkpoint()

    # Send more events after checkpoint
    ds_manager._send_file_change(f"{do_manager.email}/file3.txt", "content3")
    ds_manager._send_file_change(f"{do_manager.email}/file4.txt", "content4")

    # DO syncs again
    do_manager.sync(auto_checkpoint=False)

    # Verify rolling state exists and has the new events
    rs = do_manager._connection_router.get_rolling_state()
    assert rs is not None
    assert rs.event_count == 2  # file3 and file4


def test_fresh_login_uses_checkpoint_and_rolling_state():
    """Test that fresh login downloads checkpoint + rolling state instead of all events."""

    ds_manager, do_manager = SyftboxManager.pair_with_mock_drive_service_connection()
    do_manager.datasite_owner_syncer.perm_context.open(".").grant_write_access(
        ds_manager.email
    )

    # Send events and create checkpoint
    ds_manager._send_file_change(f"{do_manager.email}/file1.txt", "content1")
    ds_manager._send_file_change(f"{do_manager.email}/file2.txt", "content2")
    do_manager.sync(auto_checkpoint=False)
    do_manager.create_checkpoint()

    # Verify checkpoint exists with 2 files
    checkpoint = do_manager._connection_router.get_latest_checkpoint()
    assert len(checkpoint.files) == 2

    # Send more events after checkpoint
    ds_manager._send_file_change(f"{do_manager.email}/file3.txt", "content3")
    do_manager.sync(auto_checkpoint=False)

    # Verify rolling state exists
    rolling_state = do_manager._connection_router.get_rolling_state()
    assert rolling_state is not None
    assert rolling_state.event_count >= 1

    # Simulate fresh login by clearing cache and resetting initial_sync_done
    do_manager.datasite_owner_syncer.event_cache.clear_cache()
    assert len(do_manager.datasite_owner_syncer.event_cache.file_hashes) == 0
    do_manager.datasite_owner_syncer.initial_sync_done = False

    # Track how many individual events are downloaded
    download_count = 0
    original_download = (
        do_manager.datasite_owner_syncer.download_events_message_by_id_with_connection
    )

    def counted_download(event_id):
        nonlocal download_count
        download_count += 1
        return original_download(event_id)

    do_manager.datasite_owner_syncer.download_events_message_by_id_with_connection = (
        counted_download
    )

    # Sync should use checkpoint + rolling state
    do_manager.sync(auto_checkpoint=False)

    # With rolling state, we shouldn't need to download individual events
    assert download_count == 0, (
        f"Expected 0 individual event downloads, but got {download_count}"
    )

    # Verify checkpoint files are in the cache (at minimum)
    cache = do_manager.datasite_owner_syncer.event_cache
    assert len(cache.file_hashes) >= 2, (
        f"Expected at least 2 files from checkpoint, got {len(cache.file_hashes)}"
    )


def test_checkpoint_resets_rolling_state():
    """Test that creating a new checkpoint resets the rolling state."""
    ds_manager, do_manager = SyftboxManager.pair_with_mock_drive_service_connection()
    do_manager.datasite_owner_syncer.perm_context.open(".").grant_write_access(
        ds_manager.email
    )

    # Send events and create checkpoint
    ds_manager._send_file_change(f"{do_manager.email}/file1.txt", "content1")
    do_manager.sync(auto_checkpoint=False)
    do_manager.create_checkpoint()

    # Send more events
    ds_manager._send_file_change(f"{do_manager.email}/file2.txt", "content2")
    ds_manager._send_file_change(f"{do_manager.email}/file3.txt", "content3")
    do_manager.sync(auto_checkpoint=False)

    # Verify rolling state has 2 events
    rs = do_manager._connection_router.get_rolling_state()
    assert rs is not None
    assert rs.event_count == 2

    # Create another checkpoint
    do_manager.create_checkpoint()

    # Rolling state should be deleted/reset
    rs = do_manager._connection_router.get_rolling_state()
    assert rs is None or rs.event_count == 0


def test_rolling_state_deduplicates_by_path():
    """Test that rolling state only keeps the latest event per file path."""
    rs = RollingStateV1(
        email="test@test.com",
        base_checkpoint_timestamp=1000.0,
    )

    # Add multiple events for the same file
    event1 = get_mock_event("test@test.com/file.txt")
    event1.content = "version1"
    rs.add_event(event1)
    assert rs.event_count == 1

    event2 = get_mock_event("test@test.com/file.txt")
    event2.content = "version2"
    rs.add_event(event2)

    # Should still be 1 event (replaced, not appended)
    assert rs.event_count == 1
    assert rs.events[0].content == "version2"

    # Add a different file
    event3 = get_mock_event("test@test.com/other.txt")
    rs.add_event(event3)
    assert rs.event_count == 2


def test_rolling_state_clear_resets_base_timestamp():
    """Test that clear() resets events and updates base_checkpoint_timestamp."""
    rs = RollingStateV1(
        email="test@test.com",
        base_checkpoint_timestamp=1000.0,
    )

    event = get_mock_event("test@test.com/file.txt")
    rs.add_event(event)
    assert rs.event_count == 1
    assert rs.base_checkpoint_timestamp == 1000.0

    # Clear with new timestamp
    rs.clear(new_base_checkpoint_timestamp=2000.0)

    assert rs.event_count == 0
    assert rs.base_checkpoint_timestamp == 2000.0
    assert rs.last_event_timestamp is None


def test_no_rolling_state_when_owner_state_disabled():
    """Rolling state is owner-only state, so it goes off with the rest.

    This is the write that costs the most: the upload threshold is 1, so
    without this gate an enclave would push a rolling state per event.
    """
    ds_manager, do_manager = SyftboxManager.pair_with_mock_drive_service_connection(
        persist_owner_state=False,
    )
    do_manager.datasite_owner_syncer.perm_context.open(".").grant_write_access(
        ds_manager.email
    )

    ds_manager._send_file_change(f"{do_manager.email}/file1.txt", "content1")
    ds_manager._send_file_change(f"{do_manager.email}/file2.txt", "content2")
    do_manager.sync()

    assert do_manager._connection_router.get_rolling_state() is None

    syncer = do_manager.datasite_owner_syncer
    assert not (syncer.syftbox_folder / CACHE_DIR / ROLLING_STATE_FILENAME).exists()
    # Nothing is tracked in memory either - there is nothing to track it for.
    assert syncer._rolling_state is None


def test_rolling_state_read_retries_drive_error(monkeypatch):
    do_cached_client, _ = pair_with_mock_service("do@example.com", "ds@example.com")
    store = DriveOwnerStoreConnection(do_cached_client)
    store.put_rolling_state("rolling_state_1.0.tar.gz", b"state")

    fail_next_listing(monkeypatch, ROLLING_STATE_FILENAME_PREFIX)
    assert store.get_rolling_state() == b"state"


def test_rolling_state_read_while_drive_is_down_raises(monkeypatch):
    do_cached_client, _ = pair_with_mock_service("do@example.com", "ds@example.com")
    store = DriveOwnerStoreConnection(do_cached_client)
    store.put_rolling_state("rolling_state_1.0.tar.gz", b"state")

    def drive_down(self, file_id: str) -> bytes:
        raise ConnectionResetError("Drive is down")

    monkeypatch.setattr(GDriveClient, "download_file", drive_down)
    with pytest.raises(ConnectionUnavailableError):
        store.get_rolling_state()


def test_rolling_state_listing_while_drive_is_down_raises(monkeypatch):
    do_cached_client, _ = pair_with_mock_service("do@example.com", "ds@example.com")
    store = DriveOwnerStoreConnection(do_cached_client)
    store.put_rolling_state("rolling_state_1.0.tar.gz", b"state")

    def drive_down(self) -> dict:
        raise ConnectionRefusedError("Drive is down")

    monkeypatch.setattr(MockListRequest, "execute", drive_down)
    with pytest.raises(ConnectionUnavailableError):
        store.get_rolling_state()


def test_rolling_state_download_error_raises(monkeypatch):
    do_cached_client, _ = pair_with_mock_service("do@example.com", "ds@example.com")
    store = DriveOwnerStoreConnection(do_cached_client)
    store.put_rolling_state("rolling_state_1.0.tar.gz", b"state")

    def forbidden(self, file_id: str) -> bytes:
        raise http_error(403, "cannotDownloadFile", "The file cannot be downloaded")

    monkeypatch.setattr(GDriveClient, "download_file", forbidden)
    with pytest.raises(HttpError):
        store.get_rolling_state()

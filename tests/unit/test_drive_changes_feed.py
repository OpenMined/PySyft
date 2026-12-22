"""Peering through Drive's changes feed, while Drive's search does not show the
files another account shared yet, as on a Workspace account."""

import pytest

from syft.sync.connections.drive import drive_changes_feed
from syft.sync.connections.drive.drive_cache import DriveFileFilter
from syft.sync.connections.drive.drive_cached_client import DriveCachedClient
from syft.sync.connections.drive.drive_changes_feed import DriveChangesFeedAPI
from syft.sync.connections.drive.drive_connections import drive_cached_client_of
from syft.sync.connections.drive.drive_p2p import DriveP2PConnection
from syft.sync.connections.drive.drive_peering import (
    SYFT_VERSION_FILE,
    DrivePeeringConnection,
)
from syft.sync.connections.drive.mock_drive_service import (
    MockDriveFile,
    pair_with_mock_service,
)
from syft.sync.connections.naming import is_message_file_name
from syft.sync.connections.types import MessageKind
from syft.sync.syftbox_manager import SyftboxManager
from tests.unit.test_sync_manager import path_for_job
from tests.unit.test_validate_peer_ready import _start_both_then_request
from tests.unit.utils import grant_job_inbox_access

DO = "do@test.com"
DS = "ds@test.com"


def _cached_client(manager: SyftboxManager):
    return drive_cached_client_of(manager._connection_router.connections)


def _peered_while_search_hides_shared_files():
    """(ds_manager, do_manager), peered after search stopped showing the files
    another account owns."""
    ds_manager, do_manager = SyftboxManager.pair_with_mock_drive_service_connection(
        email1=DO, email2=DS, add_peers=False
    )
    backing_store = _cached_client(ds_manager).client.drive_service._backing_store
    backing_store.search_hides_shared_files = True
    _start_both_then_request(ds_manager, do_manager)
    do_manager.approve_peer_request(DS)
    return ds_manager, do_manager


def test_peering_and_sync_work_while_search_hides_shared_files():
    ds_manager, do_manager = _peered_while_search_hides_shared_files()

    assert ds_manager.wait_until_peered(DO, timeout=1).is_approved
    assert do_manager.validate_peer_ready(DS).is_approved
    grant_job_inbox_access(do_manager, DS)
    ds_manager._send_file_change(path_for_job(DO, DS), "Hello, world!")
    do_manager.sync()
    ds_manager.sync()

    ds_cache = ds_manager.datasite_watcher_syncer.datasite_watcher_cache
    assert len(ds_cache.rolling_state_per_peer[DO].events) == 1


def test_feed_without_bookmark_warns_then_reads_changes():
    ds_manager, _ = SyftboxManager.pair_with_mock_drive_service_connection(
        email1=DO, email2=DS, add_peers=False
    )
    cached_client = _cached_client(ds_manager)
    late_feed = DriveChangesFeedAPI(cached_client.client)
    with pytest.warns(UserWarning, match="bookmark only now"):
        assert late_feed.read_new_changes() == []
    store = cached_client.client.drive_service._backing_store
    store.add_file(MockDriveFile(name="new_file", owners=[{"emailAddress": DS}]))

    assert [c.name for c in late_feed.read_new_changes()] == ["new_file"]


def test_removed_peer_info_file_is_not_read_again():
    ds_manager, do_manager = _peered_while_search_hides_shared_files()
    ds_manager.load_peers()
    ds_peering = ds_manager._connection_router.connections.peering_con
    assert ds_peering.read_peer_info(DO) is not None

    do_store = _cached_client(do_manager).client.drive_service._backing_store
    [do_peer_info_file] = [
        f
        for f in do_store.files.values()
        if f.name == SYFT_VERSION_FILE and f.owners[0]["emailAddress"] == DO
    ]
    do_store.delete_file(do_peer_info_file.id)
    ds_manager._connection_router.update_cache_from_changes_feed()

    assert ds_peering.read_peer_info(DO) is None


def test_feed_drops_own_file_another_process_deleted():
    do_cached_client, _ = pair_with_mock_service(DO, DS)
    do_cached_client.start()
    other_process = DriveCachedClient.from_service(
        DO, do_cached_client.client.drive_service
    )
    syftbox_folder_id = do_cached_client.get_syftbox_folder_id()
    file_id = do_cached_client.create_file("notes.txt", syftbox_folder_id, None)
    notes_filter = DriveFileFilter(name="notes.txt", parent_id=syftbox_folder_id)

    other_process.delete_file(file_id)
    do_cached_client.update_cache_from_changes_feed()

    assert do_cached_client.find_file_id(notes_filter) is None


def test_feed_leaves_out_message_files():
    do_cached_client, ds_cached_client = pair_with_mock_service(DO, DS)
    do_cached_client.start()
    DrivePeeringConnection(ds_cached_client).open_channels(DO)
    DriveP2PConnection(ds_cached_client).send(
        DO, "msgv2_1.0_abc.tar.gz", b"job", MessageKind.PROPOSED_CHANGES
    )

    do_cached_client.update_cache_from_changes_feed()

    cached_names = [f.name for f in do_cached_client.cache.find(DriveFileFilter())]
    assert cached_names
    assert not any(is_message_file_name(name) for name in cached_names)


def test_changes_feed_reads_every_page(monkeypatch):
    monkeypatch.setattr(drive_changes_feed, "CHANGES_PAGE_SIZE", 2)
    ds_manager, _ = SyftboxManager.pair_with_mock_drive_service_connection(
        email1=DO, email2=DS, add_peers=False
    )
    cached_client = _cached_client(ds_manager)
    cached_client.changes_feed.read_new_changes()
    store = cached_client.client.drive_service._backing_store
    new_files = [
        MockDriveFile(name=f"file_{i}", owners=[{"emailAddress": DS}]) for i in range(5)
    ]
    for new_file in new_files:
        store.add_file(new_file)

    changes = cached_client.changes_feed.read_new_changes()

    assert [c.name for c in changes] == [f.name for f in new_files]
    assert cached_client.changes_feed.read_new_changes() == []

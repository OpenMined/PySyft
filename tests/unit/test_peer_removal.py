"""A peer that deletes its SyftBox is noticed by the other side.

Every SyftBox publishes a random SyftBox id in SYFT_version.json, and a new
SyftBox gets a new one. An accepted peer whose channels are gone, or that
publishes a new SyftBox id, is removed with everything known of it. Both sides
then start from scratch: the user adds the peer again.
"""

import pytest

from syft.sync.peers.exceptions import SyftPeerNotReadyError
from syft.sync.connections.drive.drive_cached_client import DriveCachedClient
from syft.sync.connections.drive.drive_connections import drive_cached_client_of
from syft.sync.connections.drive.mock_drive_service import (
    MockDriveBackingStore,
    MockDriveService,
)
from syft.sync.encryption_policy import EncryptionPolicy
from syft.sync.peers.peer import Peer, PeerState
from syft.sync.syftbox_manager import SyftboxManager, SyftboxManagerConfig
from syft.sync.sync.caches.datasite_watcher_cache import DataSiteWatcherCache
from tests.unit.test_sync_manager import path_for_job
from tests.unit.utils import grant_job_inbox_access

DO = "do@test.com"
DS = "ds@test.com"
JOB_FILE = path_for_job(DO, DS)
NEW_JOB_FILE = path_for_job(DO, DS, "new.job")


def _backing_store(manager: SyftboxManager) -> MockDriveBackingStore:
    """The mock Drive that ``manager`` works on."""
    cached_client = drive_cached_client_of(manager._connection_router.connections)
    return cached_client.client.drive_service._backing_store


def _log_in(
    email: str,
    store: MockDriveBackingStore,
    has_do_role: bool,
    encryption: bool = False,
) -> SyftboxManager:
    """A new login of ``email`` on the mock Drive ``store``, with an empty
    local SyftBox, as a DO or as a DS."""
    config = SyftboxManagerConfig._base_config_for_testing(
        email=email,
        has_do_role=has_do_role,
        has_ds_role=not has_do_role,
        encryption_policy=EncryptionPolicy.from_bool(encryption),
    )
    cached_client = DriveCachedClient.from_service(
        email, MockDriveService(store, email)
    )
    manager = SyftboxManager.from_config(
        config, SyftboxManager._drive_connections(cached_client)
    )
    manager.peer_manager.write_own_peer_info()
    return manager


def _pair_with_job_received(
    encryption: bool = False,
) -> tuple[SyftboxManager, SyftboxManager]:
    """A peered DS and DO, where the DS holds a job file the DO sent back."""
    ds, do = SyftboxManager.pair_with_mock_drive_service_connection(
        email1=DO, email2=DS, encryption=encryption
    )
    grant_job_inbox_access(do, DS)
    ds._send_file_change(JOB_FILE, "print('hi')")
    do.sync()
    ds.sync()
    assert JOB_FILE in _received_files(ds)
    return ds, do


def _delete_do_syftbox_and_approve_old_request(
    do: SyftboxManager, encryption: bool = False
) -> SyftboxManager:
    """The DO deletes its SyftBox, logs in again, and approves the request the
    DS made before, while the DS has not loaded its peers."""
    do.delete_syftbox(verbose=False, broadcast_delete_events=False)
    new_do = _log_in(DO, _backing_store(do), has_do_role=True, encryption=encryption)
    new_do.load_peers()
    new_do.approve_peer_request(DS, verbose=False)
    return new_do


def _send_and_receive_job(ds: SyftboxManager, do: SyftboxManager) -> None:
    grant_job_inbox_access(do, DS)
    ds._send_file_change(NEW_JOB_FILE, "print('again')")
    do.sync()
    ds.sync()


def _received_files(ds: SyftboxManager) -> list[str]:
    return ds.datasite_watcher_syncer.datasite_watcher_cache.file_connection.get_keys()


def _has_folders_for(ds: SyftboxManager, peer_email: str) -> bool:
    """Whether the inbox or outbox folder ``ds`` made for ``peer_email`` exists,
    as Drive finds it now."""
    cached_client = drive_cached_client_of(ds._connection_router.connections)
    cached_client.reset_caches()
    inbox_id = cached_client.get_peer_datasite_inbox_id(peer_email)
    outbox_id = cached_client.get_peer_datasite_outbox_id(peer_email)
    return inbox_id is not None or outbox_id is not None


def _published_syftbox_id(manager: SyftboxManager) -> str:
    return manager._connection_router.read_own_peer_info_file().syftbox_id


def test_pending_request_without_channels_not_deleted_syftbox():
    # A peer I requested opens its channels to me only when it approves.
    peer = Peer(email=DO, state=PeerState.REQUESTED_BY_ME, has_channels_to_me=False)

    assert not peer.deleted_syftbox


def test_syftbox_id_kept_by_next_login():
    ds, do = _pair_with_job_received()
    do_again = _log_in(DO, _backing_store(do), has_do_role=True)

    assert _published_syftbox_id(do_again) == _published_syftbox_id(do)
    recorded_id = ds.peer_manager.get_cached_peer(DO).recorded_syftbox_id
    assert recorded_id == _published_syftbox_id(do)


def test_version_file_without_syftbox_id_keeps_peer():
    # An earlier release writes the file without the id.
    ds, do = _pair_with_job_received()
    earlier_info = do.peer_manager.get_own_peer_info().model_copy(
        update={"syftbox_id": None}
    )
    do._connection_router.write_peer_info_file(earlier_info)

    ds.sync()

    assert not ds.peer_manager.get_cached_peer(DO).has_new_syftbox
    assert JOB_FILE in _received_files(ds)


def test_syftbox_id_new_after_delete_syftbox():
    ds, do = _pair_with_job_received()
    old_id = _published_syftbox_id(do)

    do.delete_syftbox(verbose=False, broadcast_delete_events=False)
    do.peer_manager.write_own_peer_info()

    assert _published_syftbox_id(do) != old_id


def test_ds_removes_do_that_deleted_syftbox(capsys):
    ds, do = _pair_with_job_received()
    do.delete_syftbox(verbose=False, broadcast_delete_events=False)
    capsys.readouterr()

    ds.load_peers()

    assert ds.peer_manager.get_cached_peer(DO) is None
    assert not _has_folders_for(ds, DO)
    peering = ds._connection_router.connections.peering_con
    assert DO not in peering.read_peer_registry(force_download=True)
    assert _received_files(ds) == []
    out = capsys.readouterr().out
    assert f"{DO} deleted its SyftBox" in out
    assert f"client.add_peer('{DO}')" in out
    # The removal is saved, so a later login has no such peer either.
    restarted_ds = _log_in(DS, _backing_store(ds), has_do_role=False)
    restarted_ds.load_peers()
    assert restarted_ds.peer_manager.get_cached_peer(DO) is None


def test_failed_data_deletion_retried_next_load(monkeypatch):
    ds, do = _pair_with_job_received()
    do.delete_syftbox(verbose=False, broadcast_delete_events=False)

    def fail_delete_peer_data(cache: DataSiteWatcherCache, peer_email: str) -> None:
        raise ConnectionError("Drive cannot be reached")

    monkeypatch.setattr(DataSiteWatcherCache, "delete_peer_data", fail_delete_peer_data)
    with pytest.raises(ConnectionError):
        ds.load_peers()
    monkeypatch.undo()
    ds.load_peers()

    assert ds.peer_manager.get_cached_peer(DO) is None
    assert _received_files(ds) == []


def test_ds_add_peer_connects_again_after_removal():
    ds, do = _pair_with_job_received(encryption=True)
    do.delete_syftbox(verbose=False, broadcast_delete_events=False)
    ds.load_peers()
    new_do = _log_in(DO, _backing_store(do), has_do_role=True, encryption=True)

    ds.add_peer(DO, sync=False)
    new_do.load_peers()
    new_do.approve_peer_request(DS, verbose=False)
    ds.sync()
    _send_and_receive_job(ds, new_do)

    assert [p.email for p in ds.peer_manager.approved_peers] == [DO]
    assert _received_files(ds) == [NEW_JOB_FILE]


def test_both_peer_again_after_do_approved_old_request(capsys):
    # The DO approved the old request from a new SyftBox before the DS noticed.
    # Its key is new, and only add_peer may trust it.
    ds, do = _pair_with_job_received(encryption=True)
    new_do = _delete_do_syftbox_and_approve_old_request(do, encryption=True)
    capsys.readouterr()

    ds.sync()

    assert ds.peer_manager.get_cached_peer(DO) is None
    assert not _has_folders_for(ds, DO)
    assert _received_files(ds) == []
    assert f"client.add_peer('{DO}')" in capsys.readouterr().out
    with pytest.raises(SyftPeerNotReadyError):
        ds._send_file_change(path_for_job(DO, DS, "blocked.job"), "print('no')")
    # The DO then finds the channels of the DS gone, and removes it too.
    new_do.load_peers()
    assert new_do.peer_manager.get_cached_peer(DS) is None

    ds.add_peer(DO, sync=False)
    new_do.load_peers()
    new_do.approve_peer_request(DS, verbose=False)
    ds.sync()
    _send_and_receive_job(ds, new_do)
    assert NEW_JOB_FILE in _received_files(ds)


def test_do_sends_everything_to_ds_approved_after_removal():
    ds, do = _pair_with_job_received()
    ds.delete_syftbox(verbose=False, broadcast_delete_events=False)
    do.load_peers()
    assert do.peer_manager.get_cached_peer(DS) is None

    new_ds = _log_in(DS, _backing_store(ds), has_do_role=False)
    new_ds.add_peer(DO, sync=False)
    do.load_peers()
    do.approve_peer_request(DS, verbose=False)
    do.sync()
    new_ds.sync()

    assert JOB_FILE in _received_files(new_ds)


def test_first_seen_syftbox_id_keeps_data():
    # The peer list of a DS that upgraded from syft 0.10.2: an entry without a
    # version or a SyftBox id.
    ds, do = _pair_with_job_received()
    peering = ds._connection_router.connections.peering_con
    peer_list = peering.read_peer_registry()
    bundle = peer_list[DO]["public_encryption_bundle"]
    peer_list[DO] = {"state": "accepted", "public_encryption_bundle": bundle}
    peering._write_peers_json(peer_list)

    ds.sync()

    recorded_id = ds.peer_manager.get_cached_peer(DO).recorded_syftbox_id
    assert recorded_id == _published_syftbox_id(do)
    assert JOB_FILE in _received_files(ds)

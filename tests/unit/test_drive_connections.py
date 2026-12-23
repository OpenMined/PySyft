"""The connections on Google Drive, and the router that calls them.

These tests pin what each job promises, on the mock Drive service the rest of
the suite uses.
"""

import inspect
import io
import threading
import time
import uuid
import warnings
from collections import Counter
from unittest.mock import Mock

import pytest
from googleapiclient.errors import HttpError

from syft.sync.connections.drive.drive_connections import DriveTransport
import syft.sync.connections.connection_router as connection_router_module
from syft.sync.connections.connection_router import ConnectionRouter
from syft.sync.connections.drive import drive_p2p, mock_drive_service
from syft.sync.connections.drive.drive_cached_client import DriveCachedClient
from syft.sync.connections.drive.drive_collections import (
    CollectionFolder,
    DriveCollectionsConnection,
)
from syft.sync.connections.drive.drive_owner_store import DriveOwnerStoreConnection
from syft.sync.connections.drive.drive_p2p import (
    OUTBOX_LOOKBACK_SECONDS,
    DriveP2PConnection,
)
from syft.sync.connections.drive.drive_peering import DrivePeeringConnection
from syft.sync.connections.drive.drive_watcher_store import (
    DriveWatcherStoreConnection,
)
from syft.sync.connections.drive.gdrive_client import GDriveClient
from syft.sync.connections.drive.mock_drive_service import (
    MockDeleteRequest,
    MockDriveBackingStore,
    MockDriveService,
    http_error,
    pair_with_mock_service,
)
from syft.sync.encryption_policy import EncryptionPolicy
from syft.sync.events.file_change_event import FileChangeEventsMessage
from syft.sync.messages.proposed_filechange import ProposedFileChangesMessage
from syft.sync.platforms.gdrive_files_platform import GdriveFilesPlatform
from syft.sync.syftbox_manager import SyftboxManager
from syft.sync.sync import datasite_owner_syncer
from syft.sync.connections.exceptions import ConnectionUnavailableError
from syft.sync.connections.protocols import (
    CollectionsConnection,
    Connections,
    OwnerStoreConnection,
    P2PConnection,
    PeeringConnection,
    WatcherStoreConnection,
)
from syft.sync.connections.types import MessageKind, RawMessage, SendStatus
from syft.sync.version.peer_info import PeerInfo
from syft.sync.version.version_info import VersionInfo
from tests.unit.test_sync_manager import _store_knowing

DO = "do@example.com"
DS = "ds@example.com"
DATASETS = "syft_datasetcollection"


def _drive_down(self, file_id: str) -> bytes:
    raise ConnectionResetError("Drive is down")


def _proposal_name(ts: float) -> str:
    return f"msgv2_{ts}_{uuid.uuid4().hex}.tar.gz"


def _events_name(ts: float) -> str:
    return f"syfteventsmessagev3_{ts}_{uuid.uuid4()}.tar.gz"


@pytest.fixture
def pair():
    """DO and DS cached clients over one mock Drive, with the DS's channels open."""
    do_cached_client, ds_cached_client = pair_with_mock_service(DO, DS)
    DrivePeeringConnection(ds_cached_client).open_channels(DO)
    return do_cached_client, ds_cached_client


# -- the connections --------------------------------------------------------------


def test_drive_connections_do_every_job():
    do_cached_client, _ = pair_with_mock_service(DO, DS)
    connections = DriveTransport(do_cached_client).build_connections()
    assert isinstance(connections, Connections)
    assert isinstance(connections.p2p_con, P2PConnection)
    assert isinstance(connections.owner_store_con, OwnerStoreConnection)
    assert isinstance(connections.watcher_store_con, WatcherStoreConnection)
    assert isinstance(connections.collections_con, CollectionsConnection)
    assert isinstance(connections.peering_con, PeeringConnection)
    assert isinstance(connections.platform, GdriveFilesPlatform)


def test_login_on_new_account_searches_each_folder_once(monkeypatch):
    calls = _count_drive_calls(monkeypatch)
    service = MockDriveService(MockDriveBackingStore(), DO)
    cached_client = DriveCachedClient.from_service(DO, service)
    cached_client.get_syftbox_folder_id()
    cached_client.get_personal_syftbox_folder_id()

    # One search for /SyftBox and one for the personal folder; login creates both.
    assert calls == Counter(list=2)


# -- P2PConnection ----------------------------------------------------------------


def test_a_proposed_change_sent_through_p2p_reaches_the_owner_inbox(pair):
    do_cached_client, ds_cached_client = pair
    status = DriveP2PConnection(ds_cached_client).send(
        DO, _proposal_name(1.0), b"job", MessageKind.PROPOSED_CHANGES
    )
    assert status is SendStatus.DELIVERED
    [message] = DriveP2PConnection(do_cached_client).receive(
        DS, MessageKind.PROPOSED_CHANGES
    )
    assert (message.sender, message.kind, message.data) == (
        DS,
        MessageKind.PROPOSED_CHANGES,
        b"job",
    )


def test_inbox_messages_are_received_oldest_first_up_to_max(pair):
    do_cached_client, ds_cached_client = pair
    names = {submitted: _proposal_name(submitted) for submitted in (2.0, 1.0, 3.0)}
    for submitted, name in names.items():
        DriveP2PConnection(ds_cached_client).send(
            DO, name, f"job {submitted}".encode(), MessageKind.PROPOSED_CHANGES
        )
    p2p = DriveP2PConnection(do_cached_client)

    received = p2p.receive(DS, MessageKind.PROPOSED_CHANGES, max_messages=2)
    assert [(m.msg_id, m.data) for m in received] == [
        (names[1.0], b"job 1.0"),
        (names[2.0], b"job 2.0"),
    ]


def test_cached_client_calls_drive_at_first_start_only(monkeypatch):
    calls = _count_drive_calls(monkeypatch)
    take_bookmark = mock_drive_service.MockStartPageTokenRequest.execute

    def counted_take_bookmark(self):
        calls["bookmark"] += 1
        return take_bookmark(self)

    monkeypatch.setattr(
        mock_drive_service.MockStartPageTokenRequest, "execute", counted_take_bookmark
    )
    backing_store = mock_drive_service.MockDriveBackingStore()
    service = mock_drive_service.MockDriveService(backing_store, DO)

    cached_client = DriveCachedClient.from_service(DO, service)
    calls_at_build = sum(calls.values())
    cached_client.start()
    calls_at_first_start = dict(calls)
    cached_client.start()

    assert calls_at_build == 0
    assert calls_at_first_start["bookmark"] == 1
    assert calls_at_first_start["list"] > 0
    assert dict(calls) == calls_at_first_start


def _count_drive_calls(monkeypatch) -> Counter:
    """Count mock Drive calls by kind: list, get, update, batch and get_media.
    A batch request also counts each update inside it."""
    calls = Counter()
    lock = threading.Lock()

    def count(kind: str) -> None:
        with lock:
            calls[kind] += 1

    for kind, request_class in (
        ("list", mock_drive_service.MockListRequest),
        ("get", mock_drive_service.MockGetRequest),
        ("update", mock_drive_service.MockUpdateRequest),
        ("batch", mock_drive_service.MockBatchHttpRequest),
    ):
        original = request_class.execute

        def counted(self, *args, _kind=kind, _original=original, **kwargs):
            count(_kind)
            return _original(self, *args, **kwargs)

        monkeypatch.setattr(request_class, "execute", counted)
    original_get_media = mock_drive_service.MockFilesResource.get_media

    def counted_get_media(self, *args, **kwargs):
        count("get_media")
        return original_get_media(self, *args, **kwargs)

    monkeypatch.setattr(
        mock_drive_service.MockFilesResource, "get_media", counted_get_media
    )
    return calls


def _send_proposals(ds_cached_client, count: int) -> list[str]:
    names = [_proposal_name(float(i)) for i in range(count)]
    for name in names:
        DriveP2PConnection(ds_cached_client).send(
            DO, name, name.encode(), MessageKind.PROPOSED_CHANGES
        )
    return names


def test_receiving_inbox_lists_once_and_downloads_each_message(pair, monkeypatch):
    do_cached_client, ds_cached_client = pair
    p2p = DriveP2PConnection(do_cached_client)
    p2p.receive(DS, MessageKind.PROPOSED_CHANGES)  # finds the inbox folder once
    names = _send_proposals(ds_cached_client, 3)

    calls = _count_drive_calls(monkeypatch)
    received = p2p.receive(DS, MessageKind.PROPOSED_CHANGES)

    assert [(m.msg_id, m.data) for m in received] == [(n, n.encode()) for n in names]
    assert calls == Counter(list=1, get_media=3)


def test_inbox_messages_download_at_the_same_time(pair, monkeypatch):
    do_cached_client, ds_cached_client = pair
    _send_proposals(ds_cached_client, 3)
    running, most_running = [0], [0]
    lock = threading.Lock()
    original_download = GDriveClient.download_file

    def slow_download(self, file_id: str) -> bytes:
        with lock:
            running[0] += 1
            most_running[0] = max(most_running[0], running[0])
        time.sleep(0.05)
        with lock:
            running[0] -= 1
        return original_download(self, file_id)

    monkeypatch.setattr(GDriveClient, "download_file", slow_download)
    DriveP2PConnection(do_cached_client).receive(DS, MessageKind.PROPOSED_CHANGES)
    assert most_running[0] > 1


def test_marking_inbox_message_processed_is_one_drive_call(pair, monkeypatch):
    do_cached_client, ds_cached_client = pair
    _send_proposals(ds_cached_client, 2)
    p2p = DriveP2PConnection(do_cached_client)
    first, second = p2p.receive(DS, MessageKind.PROPOSED_CHANGES)
    p2p.mark_processed(first)  # finds or creates the archive folder once

    calls = _count_drive_calls(monkeypatch)
    p2p.mark_processed(second)

    assert calls == Counter(update=1)
    assert p2p.receive(DS, MessageKind.PROPOSED_CHANGES) == []


def test_marking_inbox_messages_processed_is_one_batch_request(pair, monkeypatch):
    do_cached_client, ds_cached_client = pair
    _send_proposals(ds_cached_client, 4)
    p2p = DriveP2PConnection(do_cached_client)
    first, *rest = p2p.receive(DS, MessageKind.PROPOSED_CHANGES)
    p2p.mark_processed(first)  # finds or creates the archive folder once

    calls = _count_drive_calls(monkeypatch)
    p2p.mark_all_processed(rest)

    assert calls == Counter(batch=1, update=3)  # one request holding three moves
    assert p2p.receive(DS, MessageKind.PROPOSED_CHANGES) == []


def test_move_that_fails_in_batch_warns_and_rest_are_archived(pair):
    do_cached_client, ds_cached_client = pair
    _send_proposals(ds_cached_client, 2)
    p2p = DriveP2PConnection(do_cached_client)
    first, second = p2p.receive(DS, MessageKind.PROPOSED_CHANGES)
    gone = first.model_copy(update={"handle": "no-such-file"})

    with pytest.warns(UserWarning, match="Could not archive message file no-such-file"):
        p2p.mark_all_processed([gone, second])

    assert [m.msg_id for m in p2p.receive(DS, MessageKind.PROPOSED_CHANGES)] == [
        first.msg_id
    ]


def test_inbox_message_that_fails_to_download_is_skipped_with_warning(
    pair, monkeypatch
):
    do_cached_client, ds_cached_client = pair
    names = _send_proposals(ds_cached_client, 3)
    [broken_id] = [
        m["file_id"]
        for m in DriveP2PConnection(do_cached_client)._list_inbox(DS)
        if m["file_name"] == names[1]
    ]
    original_download = GDriveClient.download_file

    def download_all_but_broken(self, file_id: str) -> bytes:
        if file_id == broken_id:
            raise ValueError("file is gone")
        return original_download(self, file_id)

    monkeypatch.setattr(GDriveClient, "download_file", download_all_but_broken)
    with pytest.warns(UserWarning, match=f"Skipped message {names[1]}"):
        received = DriveP2PConnection(do_cached_client).receive(
            DS, MessageKind.PROPOSED_CHANGES
        )

    assert [m.msg_id for m in received] == [names[0], names[2]]


def test_receiving_inbox_while_drive_is_down_raises(pair, monkeypatch):
    do_cached_client, ds_cached_client = pair
    _send_proposals(ds_cached_client, 2)
    monkeypatch.setattr(GDriveClient, "download_file", _drive_down)
    with pytest.raises(ConnectionUnavailableError):
        DriveP2PConnection(do_cached_client).receive(DS, MessageKind.PROPOSED_CHANGES)


def test_processed_inbox_message_is_not_received_again(pair):
    do_cached_client, ds_cached_client = pair
    DriveP2PConnection(ds_cached_client).send(
        DO, _proposal_name(1.0), b"job", MessageKind.PROPOSED_CHANGES
    )
    p2p = DriveP2PConnection(do_cached_client)

    [message] = p2p.receive(DS, MessageKind.PROPOSED_CHANGES)
    p2p.mark_processed(message)
    assert p2p.receive(DS, MessageKind.PROPOSED_CHANGES) == []


def test_file_events_sent_through_p2p_reach_the_scientist_outbox(pair):
    do_cached_client, ds_cached_client = pair
    name = _events_name(1.0)
    status = DriveP2PConnection(do_cached_client).send(
        DS, name, b"results", MessageKind.FILE_EVENTS
    )
    assert status is SendStatus.DELIVERED
    [message] = DriveP2PConnection(ds_cached_client).receive(
        DO, MessageKind.FILE_EVENTS
    )
    assert (message.sender, message.msg_id, message.kind, message.data) == (
        DO,
        name,
        MessageKind.FILE_EVENTS,
        b"results",
    )


def test_outbox_messages_download_to_files_in_given_folder(pair, tmp_path):
    do_cached_client, ds_cached_client = pair
    name = _events_name(1.0)
    DriveP2PConnection(do_cached_client).send(
        DS, name, b"results", MessageKind.FILE_EVENTS
    )

    [message] = DriveP2PConnection(ds_cached_client).receive(
        DO, MessageKind.FILE_EVENTS, download_folder=tmp_path
    )

    assert (tmp_path / name).read_bytes() == b"results"
    assert message.data == b"results"


def test_outbox_messages_after_given_one_are_received_oldest_first(pair):
    do_cached_client, ds_cached_client = pair
    names = [_events_name(ts) for ts in (1.0, 3.0, 2.0)]
    for name in names:
        DriveP2PConnection(do_cached_client).send(
            DS, name, name.encode(), MessageKind.FILE_EVENTS
        )
    p2p = DriveP2PConnection(ds_cached_client)

    received = p2p.receive(
        DO, MessageKind.FILE_EVENTS, after=names[0], already_received={names[0]}
    )
    assert [(m.msg_id, m.data) for m in received] == [
        (names[2], names[2].encode()),
        (names[1], names[1].encode()),
    ]


def test_outbox_message_landing_after_newer_one_is_received(pair, monkeypatch):
    do_cached_client, ds_cached_client = pair
    do_p2p = DriveP2PConnection(do_cached_client)
    ds_p2p = DriveP2PConnection(ds_cached_client)
    newer, late = _events_name(2000.0), _events_name(1990.0)
    do_p2p.send(DS, newer, b"newer", MessageKind.FILE_EVENTS)
    ds_p2p.receive(DO, MessageKind.FILE_EVENTS)
    do_p2p.send(DS, late, b"late", MessageKind.FILE_EVENTS)

    calls = _count_drive_calls(monkeypatch)
    received = ds_p2p.receive(
        DO, MessageKind.FILE_EVENTS, after=newer, already_received={newer}
    )

    assert [m.msg_id for m in received] == [late]
    assert calls["get_media"] == 1  # the newer message is not downloaded again


def test_outbox_message_older_than_lookback_is_not_listed(pair):
    do_cached_client, ds_cached_client = pair
    old = _events_name(1.0)
    after = _events_name(1.0 + OUTBOX_LOOKBACK_SECONDS + 1)
    for name in (old, after):
        DriveP2PConnection(do_cached_client).send(
            DS, name, b"x", MessageKind.FILE_EVENTS
        )

    received = DriveP2PConnection(ds_cached_client).receive(
        DO, MessageKind.FILE_EVENTS, after=after, already_received={after}
    )
    assert received == []


def test_outbox_receive_stops_at_message_that_fails_to_download(pair, monkeypatch):
    do_cached_client, ds_cached_client = pair
    names = [_events_name(ts) for ts in (1.0, 2.0, 3.0)]
    for name in names:
        DriveP2PConnection(do_cached_client).send(
            DS, name, name.encode(), MessageKind.FILE_EVENTS
        )
    original_download = GDriveClient.download_file

    def download_all_but_second(self, file_id: str) -> bytes:
        data = original_download(self, file_id)
        if data == names[1].encode():
            raise ValueError("download cut off")
        return data

    monkeypatch.setattr(GDriveClient, "download_file", download_all_but_second)
    with pytest.warns(UserWarning, match=f"Skipped message {names[1]}"):
        received = DriveP2PConnection(ds_cached_client).receive(
            DO, MessageKind.FILE_EVENTS
        )

    # The third would move the reader's ``after`` past the second.
    assert [m.msg_id for m in received] == [names[0]]


def _send_events(do_cached_client, count: int) -> list[str]:
    names = [_events_name(float(i + 1)) for i in range(count)]
    for name in names:
        DriveP2PConnection(do_cached_client).send(
            DS, name, name.encode(), MessageKind.FILE_EVENTS
        )
    return names


def test_processed_outbox_messages_archived_in_one_batch_request(pair, monkeypatch):
    do_cached_client, ds_cached_client = pair
    names = _send_events(do_cached_client, 4)
    p2p = DriveP2PConnection(ds_cached_client)
    first, *rest = p2p.receive(DO, MessageKind.FILE_EVENTS)
    p2p.mark_processed(first)  # finds or creates the archive folder once

    calls = _count_drive_calls(monkeypatch)
    p2p.mark_all_processed(rest)

    assert calls == Counter(batch=1, update=3)  # one request holding three moves
    assert p2p.receive(DO, MessageKind.FILE_EVENTS) == []
    archive_folder_id = ds_cached_client.get_archive_folder_id(DO)
    archived = ds_cached_client.get_file_metadatas_from_folder(archive_folder_id)
    assert sorted(f["name"] for f in archived) == sorted(names)


def test_move_that_fails_transiently_is_tried_again(pair, monkeypatch):
    do_cached_client, ds_cached_client = pair
    _send_events(do_cached_client, 2)
    p2p = DriveP2PConnection(ds_cached_client)
    first, second = p2p.receive(DO, MessageKind.FILE_EVENTS)
    original_execute = mock_drive_service.MockUpdateRequest.execute
    failed_file_ids = set()

    def fail_first_move_once(self):
        if self._file_id == first.handle and self._file_id not in failed_file_ids:
            failed_file_ids.add(self._file_id)
            raise http_error(503, "backendError", "Backend Error")
        return original_execute(self)

    monkeypatch.setattr(
        mock_drive_service.MockUpdateRequest, "execute", fail_first_move_once
    )
    monkeypatch.setattr(drive_p2p.time, "sleep", lambda seconds: None)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        p2p.mark_all_processed([first, second])

    assert failed_file_ids == {first.handle}
    assert not [w for w in caught if "Could not archive" in str(w.message)]
    assert p2p.receive(DO, MessageKind.FILE_EVENTS) == []


def test_receiving_from_peer_without_outbox_returns_nothing(pair):
    do_cached_client, _ = pair
    p2p = DriveP2PConnection(do_cached_client)
    assert p2p.receive(DS, MessageKind.FILE_EVENTS) == []


def test_a_p2p_copy_for_another_thread_reads_the_same_outbox(pair):
    do_cached_client, _ = pair
    p2p = DriveP2PConnection(do_cached_client)
    p2p.send(DS, _events_name(1.0), b"results", MessageKind.FILE_EVENTS)
    [listed] = p2p.own_outbox_message_metadatas(DS)

    copy = p2p.clone_for_thread()
    assert copy._cached_client is not do_cached_client
    assert copy.fetch_message(listed["id"]) == b"results"


def test_an_unknown_message_kind_is_refused(pair):
    do_cached_client, _ = pair
    with pytest.raises(ValueError):
        DriveP2PConnection(do_cached_client).send(
            DS, _events_name(1.0), b"x", "unknown-kind"
        )


def test_drive_never_has_sends_waiting_for_confirmation(pair):
    do_cached_client, _ = pair
    assert DriveP2PConnection(do_cached_client).delivered() == []


# -- OwnerStoreConnection ---------------------------------------------------------


def test_owner_event_log_is_read_oldest_first(pair):
    do_cached_client, _ = pair
    store = DriveOwnerStoreConnection(do_cached_client)
    # Written out of order: Drive lists by name, newest first.
    second = store.append_event(_events_name(2.0), b"second")
    first = store.append_event(_events_name(1.0), b"first")

    assert store.list_event_handles() == [first, second]
    assert store.fetch_all_events() == [b"first", b"second"]
    assert store.fetch_events_since(None) == [b"first", b"second"]
    assert store.fetch_events_since(1.5) == [b"second"]
    assert store.fetch(first) == b"first"
    assert store.count_events_since(None) == 2
    assert store.count_events_since(1.5) == 1


def test_owner_event_count_matches_the_listed_handles(pair):
    do_cached_client, _ = pair
    store = DriveOwnerStoreConnection(do_cached_client)
    store.append_event(_events_name(1.0), b"event")
    store.append_event("syfteventsmessagev3_not-a-valid-name.tar.gz", b"junk")

    assert store.count_events_since(None) == len(store.list_event_handles()) == 1


def test_owner_event_log_read_while_drive_is_down_raises(pair, monkeypatch):
    do_cached_client, _ = pair
    store = DriveOwnerStoreConnection(do_cached_client)
    store.append_event(_events_name(2.0), b"event")

    monkeypatch.setattr(GDriveClient, "download_file", _drive_down)
    with pytest.raises(ConnectionUnavailableError):
        store.fetch_events_since(1.0)


def test_owner_event_log_download_error_raises(pair, monkeypatch):
    do_cached_client, _ = pair
    store = DriveOwnerStoreConnection(do_cached_client)
    store.append_event(_events_name(2.0), b"event")

    def forbidden(self, file_id: str) -> bytes:
        raise http_error(403, "cannotDownloadFile", "The file cannot be downloaded")

    monkeypatch.setattr(GDriveClient, "download_file", forbidden)
    with pytest.raises(HttpError):
        store.fetch_events_since(1.0)


def test_owner_store_keeps_the_newest_full_checkpoint(pair):
    do_cached_client, _ = pair
    store = DriveOwnerStoreConnection(do_cached_client)
    store.put_checkpoint("checkpoint_1.0.tar.gz", b"one")
    store.put_checkpoint("checkpoint_2.0.tar.gz", b"two")
    assert store.latest_checkpoint() == b"two"


def test_owner_store_counts_and_deletes_incremental_checkpoints(pair):
    do_cached_client, _ = pair
    store = DriveOwnerStoreConnection(do_cached_client)
    store.put_incremental("incremental_checkpoint_1_1.0.tar.gz", b"inc")
    assert store.incremental_count() == 1
    assert store.next_incremental_sequence() == 2
    assert store.all_incrementals() == [b"inc"]
    store.delete_incrementals()
    assert store.incremental_count() == 0


def test_owner_store_overwrites_and_deletes_the_rolling_state(pair):
    do_cached_client, _ = pair
    store = DriveOwnerStoreConnection(do_cached_client)
    store.put_rolling_state("rolling_state_1.0.tar.gz", b"state 1")
    store.put_rolling_state("rolling_state_2.0.tar.gz", b"state 2")
    assert store.get_rolling_state() == b"state 2"
    store.delete_rolling_state()
    assert store.get_rolling_state() is None


def test_rolling_state_put_after_restart_replaces_latest_file(pair):
    do_cached_client, _ = pair
    store = DriveOwnerStoreConnection(do_cached_client)
    store.put_rolling_state("rolling_state_1.0.tar.gz", b"state 1")
    do_cached_client.reset_caches()
    assert store.get_rolling_state() == b"state 1"

    store.put_rolling_state("rolling_state_2.0.tar.gz", b"state 2")

    rolling_state_names = [
        f.name
        for f in do_cached_client.client.drive_service._backing_store.files.values()
        if f.name.startswith("rolling_state_")
    ]
    assert rolling_state_names == ["rolling_state_1.0.tar.gz"]
    assert store.get_rolling_state() == b"state 2"


def test_checkpoint_read_does_not_search_folder_again(pair, monkeypatch):
    do_cached_client, _ = pair
    store = DriveOwnerStoreConnection(do_cached_client)
    store.put_checkpoint("checkpoint_1.0.tar.gz", b"full")
    calls = _count_drive_calls(monkeypatch)

    assert store.latest_checkpoint() == b"full"

    # One list of the checkpoint files; the folder id comes from the cache.
    assert calls["list"] == 1


def test_owner_store_files_carry_the_syft_tag(pair):
    do_cached_client, _ = pair
    store = DriveOwnerStoreConnection(do_cached_client)
    store.put_checkpoint("checkpoint_1.0.tar.gz", b"full")
    store.put_incremental("incremental_checkpoint_1_1.0.tar.gz", b"inc")
    store.put_rolling_state("rolling_state_1.0.tar.gz", b"state")

    do_files = [
        f
        for f in do_cached_client.client.drive_service._backing_store.files.values()
        if f.owners[0]["emailAddress"] == DO
    ]
    untagged = [f.name for f in do_files if f.properties != {"syft": "true"}]
    assert do_files
    assert untagged == []


# -- WatcherStoreConnection -------------------------------------------------------


def _read(get, peer: str) -> bytes | None:
    """What ``get`` writes for ``peer``, or None when it has nothing."""
    target = io.BytesIO()
    return target.getvalue() if get(peer, target) else None


def test_watcher_state_save_replaces_previous(pair):
    _, ds_cached_client = pair
    store = DriveWatcherStoreConnection(ds_cached_client)
    assert _read(store.get_checkpoint, DO) is None

    store.put_checkpoint(DO, io.BytesIO(b"checkpoint 1"))
    store.put_rolling_state(DO, io.BytesIO(b"rolling state"))
    store.put_checkpoint(DO, io.BytesIO(b"checkpoint 2"))

    assert _read(store.get_checkpoint, DO) == b"checkpoint 2"
    assert _read(store.get_rolling_state, DO) == b"rolling state"


def test_watcher_state_save_and_load_after_first_save_make_no_lookup(pair, monkeypatch):
    _, ds_cached_client = pair
    store = DriveWatcherStoreConnection(ds_cached_client)
    store.put_rolling_state(DO, io.BytesIO(b"first"))
    calls = _count_drive_calls(monkeypatch)

    store.put_rolling_state(DO, io.BytesIO(b"second"))

    assert _read(store.get_rolling_state, DO) == b"second"
    assert calls["list"] == 0


def test_watcher_state_two_folders_of_one_peer_refused(pair):
    _, ds_cached_client = pair
    DriveWatcherStoreConnection(ds_cached_client).put_rolling_state(
        DO, io.BytesIO(b"state")
    )
    first = DriveWatcherStoreConnection(ds_cached_client)
    watcher_folder_id = first._watcher_folder_id()
    assert watcher_folder_id is not None
    ds_cached_client.client.create_folder(DO, watcher_folder_id)
    store = DriveWatcherStoreConnection(ds_cached_client)

    store.peers_with_saved_state()

    with pytest.raises(RuntimeError, match="Exactly one is expected"):
        _read(store.get_rolling_state, DO)


def test_watcher_state_reset_keeps_other_peers(pair):
    _, ds_cached_client = pair
    store = DriveWatcherStoreConnection(ds_cached_client)
    other_do = "other-do@example.com"
    store.put_rolling_state(DO, io.BytesIO(b"from do"))
    store.put_rolling_state(other_do, io.BytesIO(b"from other do"))
    assert set(store.peers_with_saved_state()) == {DO, other_do}

    store.reset(DO)

    assert _read(store.get_rolling_state, DO) is None
    assert _read(store.get_rolling_state, other_do) == b"from other do"
    assert store.peers_with_saved_state() == [other_do]


# -- CollectionsConnection --------------------------------------------------------


def test_a_published_collection_is_listed_and_downloaded_by_its_reader(pair):
    do_cached_client, ds_cached_client = pair
    owner, reader = (
        DriveCollectionsConnection(do_cached_client),
        DriveCollectionsConnection(ds_cached_client),
    )
    files = {"mock.csv": b"a,b\n1,2\n"}
    content_hash = CollectionFolder.compute_hash(files)

    owner.create(DATASETS, "census", content_hash, DO)
    owner.upload(DATASETS, "census", content_hash, files)
    owner.grant_read(DATASETS, "census", content_hash, [DS])

    assert owner.list_mine(DATASETS) == ["census"]
    mine = owner.list_mine_with_permissions(DATASETS)
    assert [c.tag for c in mine] == ["census"]

    shared = reader.list_shared_with_me(DATASETS)
    assert [(c["owner_email"], c["tag"]) for c in shared] == [(DO, "census")]
    assert reader.download(DATASETS, "census", content_hash, DO) == files
    [listed] = reader.list_files(DATASETS, "census", content_hash, DO)
    assert reader.fetch_file(listed["file_id"]) == files["mock.csv"]

    owner.delete(DATASETS, "census")
    assert owner.list_mine(DATASETS) == []


def test_a_failed_collection_delete_raises(pair, monkeypatch):
    do_cached_client, _ = pair
    owner = DriveCollectionsConnection(do_cached_client)
    owner.create(DATASETS, "census", "hash", DO)

    def forbidden(self) -> None:
        raise http_error(403, "forbidden", "The user may not delete this folder")

    monkeypatch.setattr(MockDeleteRequest, "execute", forbidden)
    with pytest.raises(HttpError):
        owner.delete(DATASETS, "census")
    monkeypatch.undo()

    assert owner.list_mine(DATASETS) == ["census"]


# -- PeeringConnection ------------------------------------------------------------


def test_peering_finds_the_peer_that_opened_channels(pair):
    do_cached_client, _ = pair
    peering = DrivePeeringConnection(do_cached_client)
    assert DS in peering.incoming_peer_requests()


def test_peering_keeps_the_peer_registry(pair):
    do_cached_client, _ = pair
    peering = DrivePeeringConnection(do_cached_client)
    peering.update_peer_registry(DS, "accepted")
    assert peering.read_peer_registry(force_download=True)[DS]["state"] == "accepted"


def test_peer_registry_update_while_drive_is_down_keeps_other_peers(pair, monkeypatch):
    do_cached_client, _ = pair
    peering = DrivePeeringConnection(do_cached_client)
    peering.update_peer_registry(DS, "accepted")
    peering._peers_json_cache = None  # a new process has no cache

    monkeypatch.setattr(GDriveClient, "download_file", _drive_down)
    with pytest.raises(ConnectionUnavailableError):
        peering.update_peer_registry("other@example.com", "accepted")
    monkeypatch.undo()

    assert peering.read_peer_registry(force_download=True)[DS]["state"] == "accepted"


def test_reading_own_key_bundle_creates_no_folder(pair):
    owner = DrivePeeringConnection(pair[0])
    assert owner.read_own_key_bundle(DS) is None
    assert owner._find_encryption_bundles_folder_id() is None


def test_peering_publishes_a_key_bundle_both_sides_can_read(pair):
    do_cached_client, ds_cached_client = pair
    owner, scientist = (
        DrivePeeringConnection(do_cached_client),
        DrivePeeringConnection(ds_cached_client),
    )
    bundle = '{"bundle": "do-public-key"}'

    owner.publish_key_bundle(DS, bundle)
    owner.grant_key_bundle_read(DS)

    assert scientist.read_peer_key_bundle(DO) == bundle
    assert owner.read_own_key_bundle(DS) == bundle
    assert owner.read_own_key_bundle("someone-else@example.com") is None


def test_peering_publishes_peer_info_the_peer_can_read(pair):
    do_cached_client, ds_cached_client = pair
    owner, scientist = (
        DrivePeeringConnection(do_cached_client),
        DrivePeeringConnection(ds_cached_client),
    )
    info = PeerInfo(
        version_info=VersionInfo.current(),
        encryption_policy=EncryptionPolicy.REQUIRED,
    )

    owner.publish_peer_info(info)
    owner.grant_peer_info_read(DS, info)

    assert owner.read_own_peer_info() == info
    assert scientist.read_peer_info(DO) == info


# -- ConnectionRouter -------------------------------------------------------------


def _router_with_mock_p2p():
    do_cached_client, _ = pair_with_mock_service(DO, DS)
    p2p = Mock(spec=DriveP2PConnection)
    connections = (
        DriveTransport(do_cached_client)
        .build_connections()
        .model_copy(update={"p2p_con": p2p})
    )
    router = ConnectionRouter(
        connections=connections, peer_store=_store_knowing(DO, DS)
    )
    return router, p2p


def test_the_router_sends_file_events_through_p2p():
    router, p2p = _router_with_mock_p2p()
    message = FileChangeEventsMessage(events=[])
    router.owner_write_event_messages_to_outbox(DS, message)

    peer, msg_id, _, kind = p2p.send.call_args.args
    assert (peer, msg_id, kind) == (
        DS,
        message.message_filepath.as_string(),
        MessageKind.FILE_EVENTS,
    )


def test_the_router_sends_proposed_changes_through_p2p():
    router, p2p = _router_with_mock_p2p()
    message = ProposedFileChangesMessage(sender_email=DO, proposed_file_changes=[])
    router.watcher_send_proposed_file_changes_message(DS, message)

    peer, msg_id, _, kind = p2p.send.call_args.args
    assert (peer, msg_id, kind) == (
        DS,
        message.message_filename.as_string(),
        MessageKind.PROPOSED_CHANGES,
    )


def test_the_router_reads_the_inbox_through_p2p():
    router, p2p = _router_with_mock_p2p()
    p2p.receive.return_value = []
    assert router.owner_receive_proposed_messages(DS) == []
    p2p.receive.assert_called_once_with(DS, MessageKind.PROPOSED_CHANGES)


def test_the_router_archives_unreadable_proposal_and_returns_the_rest():
    router, p2p = _router_with_mock_p2p()
    proposal = ProposedFileChangesMessage(sender_email=DS, proposed_file_changes=[])
    unreadable = RawMessage(
        sender=DS, msg_id="bad", kind=MessageKind.PROPOSED_CHANGES, data=b"garbage"
    )
    readable = RawMessage(
        sender=DS,
        msg_id="good",
        kind=MessageKind.PROPOSED_CHANGES,
        data=proposal.as_compressed_data(),
    )
    p2p.receive.return_value = [unreadable, readable]

    with pytest.warns(UserWarning, match="Archived message bad unread"):
        pairs = router.owner_receive_proposed_messages(DS)

    assert [(raw.msg_id, message.id) for raw, message in pairs] == [
        ("good", proposal.id)
    ]
    p2p.mark_processed.assert_called_once_with(unreadable)


def test_the_router_marks_handled_messages_processed_through_p2p():
    router, p2p = _router_with_mock_p2p()
    message = RawMessage(
        sender=DS, msg_id="m", kind=MessageKind.PROPOSED_CHANGES, data=b""
    )
    router.mark_all_processed([message])
    p2p.mark_all_processed.assert_called_once_with([message])


def test_the_router_reads_the_outbox_through_p2p():
    router, p2p = _router_with_mock_p2p()
    p2p.receive.return_value = []
    received = router.watcher_receive_events_messages(
        DO, after="m", already_received={"m"}
    )
    assert list(received) == []
    p2p.receive.assert_called_once_with(
        DO,
        MessageKind.FILE_EVENTS,
        after="m",
        already_received={"m"},
        download_folder=None,
    )


def test_router_reads_unreadable_events_message_as_none():
    router, p2p = _router_with_mock_p2p()
    events = FileChangeEventsMessage(events=[])
    unreadable = RawMessage(
        sender=DS, msg_id="bad", kind=MessageKind.FILE_EVENTS, data=b"garbage"
    )
    readable = RawMessage(
        sender=DS,
        msg_id="good",
        kind=MessageKind.FILE_EVENTS,
        data=events.as_compressed_data(),
    )
    p2p.receive.return_value = [unreadable, readable]

    with pytest.warns(UserWarning, match="Skipped unreadable outbox message bad"):
        pairs = list(router.watcher_receive_events_messages(DS))

    assert [(raw.msg_id, message) for raw, message in pairs] == [
        ("bad", None),
        ("good", events),
    ]


def test_router_stops_at_events_message_not_readable_yet():
    router, p2p = _router_with_mock_p2p()
    data = FileChangeEventsMessage(events=[]).as_compressed_data()
    # The router's store knows DS only, so a stranger is not set up yet.
    p2p.receive.return_value = [
        RawMessage(
            sender=sender, msg_id=msg_id, kind=MessageKind.FILE_EVENTS, data=data
        )
        for sender, msg_id in (
            (DS, "first"),
            ("stranger@example.com", "waiting"),
            (DS, "later"),
        )
    ]

    with pytest.warns(UserWarning, match="Outbox messages of ds@example.com wait"):
        pairs = list(router.watcher_receive_events_messages(DS))

    assert [raw.msg_id for raw, _ in pairs] == ["first"]


def test_the_router_holds_no_drive_specific_code():
    source = inspect.getsource(connection_router_module).lower()
    assert "gdrive" not in source
    assert "drive_service" not in source


# -- restoring the owner's state --------------------------------------------------


def test_restoring_from_the_event_log_keeps_the_newest_version(monkeypatch):
    """A fresh client that restores from the event log alone replays the
    messages oldest first, so a file changed twice ends at its last version."""
    # At 1 the event log is not written.
    monkeypatch.setattr(
        datasite_owner_syncer, "DEFAULT_ROLLING_STATE_UPLOAD_THRESHOLD", 2
    )
    _, do = SyftboxManager.pair_with_mock_drive_service_connection(
        use_in_memory_cache=True
    )
    files = do.datasite_owner_syncer.event_cache.file_connection
    files.write_file("public/report.txt", "version 1")
    do.sync()
    files.write_file("public/report.txt", "version 2")
    do.sync()

    router = do._connection_router
    router.delete_rolling_state()
    router.delete_all_incremental_checkpoints()

    fresh = do._copy()
    fresh.datasite_owner_syncer.pull_initial_state()
    restored = fresh.datasite_owner_syncer.event_cache.file_connection.read_file(
        "public/report.txt"
    )
    assert restored == "version 2"

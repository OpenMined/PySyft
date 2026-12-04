"""A watcher deletes what it received from a peer that reset its SyftBox.

It deletes the peer's files and saved messages, and forgets which messages of
the peer it received, so the next sync lists the peer's whole outbox again.
"""

import time
import uuid
from pathlib import Path

from syft.sync.events.file_change_event import (
    FileChangeEvent,
    FileChangeEventsMessage,
)
from syft.sync.sync.caches.datasite_watcher_cache import (
    DataSiteWatcherCache,
    DataSiteWatcherCacheConfig,
)
from syft.sync.utils.syftbox_utils import get_event_hash_from_content
from tests.unit.utils import router_with_mock_connection

ME = "ds@example.com"
RESET_PEER = "do@example.com"
OTHER_PEER = "other@example.com"
OLD_JOB = "app_data/job/old.job"


def _cache(syftbox_folder: Path | None = None) -> DataSiteWatcherCache:
    """A watcher cache on disk in ``syftbox_folder``, or in memory without one."""
    config = DataSiteWatcherCacheConfig(
        email=ME,
        use_in_memory_cache=syftbox_folder is None,
        syftbox_folder=syftbox_folder,
    )
    return DataSiteWatcherCache.from_config(config, router_with_mock_connection(ME))


def _receive(cache: DataSiteWatcherCache, peer_email: str, path: str) -> str:
    """Apply a message from ``peer_email`` as sync_down does, and return its msg_id."""
    content = f"{peer_email}:{path}"
    event = FileChangeEvent(
        id=uuid.uuid4(),
        datasite_email=peer_email,
        path_in_datasite=Path(path),
        content=content,
        new_hash=get_event_hash_from_content(content),
        submitted_timestamp=time.time(),
        timestamp=time.time(),
    )
    message = FileChangeEventsMessage(events=[event])
    cache.apply_event_message(message, peer_email)
    msg_id = message.message_filepath.as_string()
    cache._record_received(peer_email, msg_id)
    return msg_id


def test_delete_peer_data_keeps_other_peers_data(tmp_path):
    syftbox = tmp_path / "SyftBox_ds"
    cache = _cache(syftbox)
    _receive(cache, RESET_PEER, OLD_JOB)
    other_peer_msg = _receive(cache, OTHER_PEER, "public/data.csv")
    dataset = syftbox / RESET_PEER / "public/syft_datasets/v0/tag"
    cache.collection_hashes[dataset] = "hash"

    cache.delete_peer_data(RESET_PEER)

    assert not (syftbox / RESET_PEER / OLD_JOB).exists()
    assert (syftbox / OTHER_PEER / "public/data.csv").exists()
    assert cache.received_msg_ids_per_peer == {OTHER_PEER: {other_peer_msg}}
    assert set(cache.last_msg_id_per_peer) == {OTHER_PEER}
    assert [Path(path).parts[0] for path in cache.file_hashes] == [OTHER_PEER]
    assert dataset not in cache.collection_hashes


def test_deleted_peer_data_not_restored_after_restart(tmp_path):
    syftbox = tmp_path / "SyftBox_ds"
    cache = _cache(syftbox)
    _receive(cache, RESET_PEER, OLD_JOB)
    cache.delete_peer_data(RESET_PEER)

    restarted = _cache(syftbox)

    assert restarted.last_msg_id_per_peer == {}
    assert restarted.received_msg_ids_per_peer == {}
    assert restarted.file_hashes == {}


def test_delete_peer_data_forgets_unreadable_messages():
    # A message that could not be read is received but never saved.
    cache = _cache()
    cache._record_received(RESET_PEER, "syfteventsmessagev3_1.0_unreadable.tar.gz")

    cache.delete_peer_data(RESET_PEER)

    assert cache.received_msg_ids_per_peer == {}


def test_delete_peer_data_skips_unreadable_saved_message(tmp_path):
    syftbox = tmp_path / "SyftBox_ds"
    cache = _cache(syftbox)
    _receive(cache, RESET_PEER, OLD_JOB)
    cache.events_connection.write_file("broken.json", "not a message")

    cache.delete_peer_data(RESET_PEER)

    assert cache.events_connection.get_keys() == ["broken.json"]


def test_delete_peer_data_keeps_files_filter_protects(tmp_path):
    syftbox = tmp_path / "SyftBox_ds"
    cache = _cache(syftbox)
    _receive(cache, RESET_PEER, "private/data.csv")
    _receive(cache, RESET_PEER, "public/data.csv")
    cache.pre_write_filter = lambda path, is_delete: "private" not in path

    cache.delete_peer_data(RESET_PEER)

    assert (syftbox / RESET_PEER / "private/data.csv").exists()
    assert not (syftbox / RESET_PEER / "public/data.csv").exists()


def test_in_memory_cache_deletes_peer_data():
    cache = _cache()
    _receive(cache, RESET_PEER, OLD_JOB)

    cache.delete_peer_data(RESET_PEER)

    assert cache.file_connection.get_keys() == []
    assert len(cache.events_connection) == 0
    assert cache.last_msg_id_per_peer == {}

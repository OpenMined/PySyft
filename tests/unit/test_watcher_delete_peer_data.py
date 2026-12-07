"""A watcher deletes what it received from a peer that reset its SyftBox.

It deletes the peer's files and the state it saved of the peer, locally and on
the DS's Drive, so the next sync lists the peer's whole outbox again.
"""

import time
import uuid
from pathlib import Path

from syft.sync.connections.connection_router import ConnectionRouter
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


def _cache(
    syftbox_folder: Path | None = None, router: ConnectionRouter | None = None
) -> DataSiteWatcherCache:
    """A watcher cache on disk in ``syftbox_folder``, or in memory without one,
    on the mock Drive of ``router``, or a new one."""
    config = DataSiteWatcherCacheConfig(
        email=ME,
        use_in_memory_cache=syftbox_folder is None,
        syftbox_folder=syftbox_folder,
    )
    return DataSiteWatcherCache.from_config(
        config, router or router_with_mock_connection(ME)
    )


def _receive(cache: DataSiteWatcherCache, peer_email: str, path: str) -> None:
    """Apply a message from ``peer_email`` and save the state, as sync_down does."""
    if not cache.has_peer_state(peer_email):
        cache.init_peer_states([peer_email])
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
    cache._record_received(peer_email, message.message_filepath.as_string())
    cache._save_checkpoint_state(peer_email)


def test_delete_peer_data_keeps_other_peers_data(tmp_path):
    syftbox = tmp_path / "SyftBox_ds"
    cache = _cache(syftbox)
    _receive(cache, RESET_PEER, OLD_JOB)
    _receive(cache, OTHER_PEER, "public/data.csv")
    dataset = syftbox / RESET_PEER / "public/syft_datasets/v0/tag"
    cache.collection_hashes[dataset] = "hash"

    cache.delete_peer_data(RESET_PEER)

    assert not (syftbox / RESET_PEER / OLD_JOB).exists()
    assert (syftbox / OTHER_PEER / "public/data.csv").exists()
    assert set(cache.rolling_state_per_peer) == {OTHER_PEER}
    assert [Path(path).parts[0] for path in cache.file_hashes] == [OTHER_PEER]
    assert dataset not in cache.collection_hashes
    assert cache.connection_router.watcher_peers_with_saved_state() == [OTHER_PEER]


def test_deleted_peer_data_not_restored_after_restart(tmp_path):
    syftbox = tmp_path / "SyftBox_ds"
    cache = _cache(syftbox)
    _receive(cache, RESET_PEER, OLD_JOB)
    cache.delete_peer_data(RESET_PEER)

    restarted = _cache(syftbox, cache.connection_router)
    restarted.init_peer_states([RESET_PEER])

    assert restarted.file_hashes == {}
    assert restarted.rolling_state_per_peer[RESET_PEER].received_msg_ids == []
    assert not (syftbox / RESET_PEER / OLD_JOB).exists()


def test_in_memory_cache_deletes_peer_data():
    cache = _cache()
    _receive(cache, RESET_PEER, OLD_JOB)

    cache.delete_peer_data(RESET_PEER)

    assert cache.file_connection.get_keys() == []
    assert cache.local_checkpoint_state_writer.get_keys() == []
    assert cache.rolling_state_per_peer == {}

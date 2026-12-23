"""A client adopts a private Drive folder from an earlier client version.

A private folder name holds the client version. After a minor upgrade the name of
the current version does not exist yet. Without adoption the client creates a new
folder, and the datasite of the user stays on Drive out of reach.

These tests cover the private folders only. The name of a P2P folder is a
rendezvous string that both peers compute, so a client must never rename one.

Adoption renames a folder and nothing else, so the new name says the current
client version while the files inside still hold what the earlier client wrote.
The last section reads a file out of an adopted folder to show where the format
is decided: the name gives the address, and the version field of each file
decides whether the content loads.
"""

import logging
from unittest.mock import Mock

import pytest

from syft.migrations import own_state_registry
from syft.sync import login_utils
from syft.sync.checkpoints.checkpoint import CHECKPOINT_CANONICAL_NAME, Checkpoint
from syft.sync.connections.drive.drive_cache import DriveFileFilter
from syft.sync.connections.drive.drive_cached_client import (
    DriveCachedClient,
    _is_any_version_of,
    _partition_by_version,
)
from syft.sync.connections.drive.drive_connections import drive_cached_client_of
from syft.sync.connections.drive.gdrive_client import GDriveClient
from syft.sync.connections.drive.gdrive_retry import execute_with_retries
from syft.sync.connections.drive.mock_drive_service import (
    MockDriveBackingStore,
    MockDriveService,
)
from syft.sync.syftbox_manager import SyftboxManager
from syft.version import SYFT_VERSION

EMAIL = "alice@example.com"


def _cached_client():
    return DriveCachedClient(GDriveClient(Mock(), Mock), EMAIL)


def _renames(cached_client):
    """Return the (fileId, new name) pairs the cached client sent to Drive."""
    return [
        (kwargs["fileId"], kwargs["body"]["name"])
        for _, kwargs in cached_client.client.drive_service.files().update.call_args_list
        if "body" in kwargs and "name" in kwargs.get("body", {})
    ]


# ---------- _partition_by_version -------------------------------------------


def test_partition_splits_compatible_older_and_newer():
    folders = [
        ("old", f"0.1.9#{EMAIL}"),
        ("same", f"0.2.5#{EMAIL}"),
        ("new", f"0.3.0#{EMAIL}"),
    ]
    compatible, older, newer = _partition_by_version(folders, current_version="0.2.7")
    assert compatible == [("same", f"0.2.5#{EMAIL}")]
    assert older == [("old", f"0.1.9#{EMAIL}")]
    assert newer == [("new", f"0.3.0#{EMAIL}")]


def test_partition_sorts_by_number_not_by_string():
    folders = [("a", f"0.1.9#{EMAIL}"), ("b", f"0.1.10#{EMAIL}")]
    _, older, _ = _partition_by_version(folders, current_version="0.2.0")
    assert [fid for fid, _ in older] == ["a", "b"]


def test_partition_drops_names_without_a_version():
    folders = [("a", f"0.1.9#{EMAIL}"), ("b", "no_version_here")]
    _, older, _ = _partition_by_version(folders, current_version="0.2.0")
    assert older == [("a", f"0.1.9#{EMAIL}")]


def test_partition_returns_empty_for_a_bad_current_version():
    folders = [("a", f"0.1.9#{EMAIL}")]
    assert _partition_by_version(folders, current_version="garbage") == ([], [], [])


def test_any_version_of_needs_same_name_around_version():
    current_version_folder_name = f"{SYFT_VERSION}#{EMAIL}"
    assert _is_any_version_of(f"0.1.9#{EMAIL}", current_version_folder_name)
    assert not _is_any_version_of(
        f"syft_datasite#0.1.9#bob@example.com#inbox#{EMAIL}",
        current_version_folder_name,
    )
    assert not _is_any_version_of(EMAIL, current_version_folder_name)


def test_personal_folder_lookup_skips_old_p2p_folder():
    # '#{email}' also matches a P2P folder name. Adopting one would rename it.
    service = MockDriveService(MockDriveBackingStore(), EMAIL)
    cached_client = DriveCachedClient.from_service(EMAIL, service)
    p2p_name = f"syft_datasite#0.0.1#bob@example.com#inbox#{EMAIL}"
    cached_client.create_folder(p2p_name, cached_client.get_syftbox_folder_id())
    cached_client.reset_caches()

    assert cached_client.find_personal_syftbox_folder_id() is None
    assert cached_client.find_file_id(DriveFileFilter(name=p2p_name)) is not None


def test_version_check_keeps_name_of_earlier_personal_folder(monkeypatch):
    backing_store = MockDriveBackingStore()
    owner_cached_client = DriveCachedClient.from_service(
        EMAIL, MockDriveService(backing_store, EMAIL)
    )
    earlier_folder_name = f"0.1.0#{EMAIL}"
    owner_cached_client.create_folder(
        earlier_folder_name, owner_cached_client.get_syftbox_folder_id()
    )
    monkeypatch.setattr(
        DriveCachedClient,
        "from_token_path",
        lambda email, token_path: DriveCachedClient.from_service(
            email, MockDriveService(backing_store, email)
        ),
    )

    login_utils._read_remote_version(EMAIL, None)

    owner_cached_client.reset_caches()
    assert (
        owner_cached_client.find_file_id(DriveFileFilter(name=earlier_folder_name))
        is not None
    )


# ---------- adoption --------------------------------------------------------


def test_a_compatible_folder_wins_and_nothing_is_renamed():
    cached_client = _cached_client()
    folders = [("same", f"0.2.5#{EMAIL}"), ("old", f"0.1.9#{EMAIL}")]
    got = cached_client.find_or_adopt_versioned_folder(
        folders, current_version_folder_name=f"0.2.7#{EMAIL}", current_version="0.2.7"
    )
    assert got == "same"
    assert _renames(cached_client) == []


def test_an_older_folder_is_adopted_by_rename():
    cached_client = _cached_client()
    folders = [("old", f"0.1.9#{EMAIL}")]
    got = cached_client.find_or_adopt_versioned_folder(
        folders, current_version_folder_name=f"0.2.7#{EMAIL}", current_version="0.2.7"
    )
    assert got == "old", "the client must keep the folder that holds the data"
    assert _renames(cached_client) == [("old", f"0.2.7#{EMAIL}")]


def test_the_highest_older_folder_is_adopted():
    cached_client = _cached_client()
    folders = [
        ("v1", f"0.1.9#{EMAIL}"),
        ("v2", f"0.1.20#{EMAIL}"),
        ("v0", f"0.0.4#{EMAIL}"),
    ]
    got = cached_client.find_or_adopt_versioned_folder(
        folders, current_version_folder_name=f"0.2.7#{EMAIL}", current_version="0.2.7"
    )
    assert got == "v2"
    assert _renames(cached_client) == [("v2", f"0.2.7#{EMAIL}")]


def test_a_newer_folder_stops_the_client():
    # A new folder here would hide data that this client cannot read. Report the
    # version to install instead.
    cached_client = _cached_client()
    folders = [("new", f"0.3.0#{EMAIL}")]
    with pytest.raises(RuntimeError, match="0.3.0"):
        cached_client.find_or_adopt_versioned_folder(
            folders,
            current_version_folder_name=f"0.2.7#{EMAIL}",
            current_version="0.2.7",
        )
    assert _renames(cached_client) == []


def test_no_folder_returns_none_so_the_caller_creates_one():
    cached_client = _cached_client()
    got = cached_client.find_or_adopt_versioned_folder(
        [], current_version_folder_name=f"0.2.7#{EMAIL}", current_version="0.2.7"
    )
    assert got is None
    assert _renames(cached_client) == []


def test_two_compatible_folders_still_raise():
    cached_client = _cached_client()
    folders = [("a", f"0.2.1#{EMAIL}"), ("b", f"0.2.2#{EMAIL}")]
    with pytest.raises(RuntimeError):
        cached_client.find_or_adopt_versioned_folder(
            folders,
            current_version_folder_name=f"0.2.7#{EMAIL}",
            current_version="0.2.7",
        )


# ---------- reading a file out of an adopted folder -------------------------


def _checkpoints_owner_with_version(checkpoint_version: str):
    """A DO whose checkpoints folder is named for an earlier client version.

    Uploads one checkpoint at `checkpoint_version`, then renames the folder as a
    pre-upgrade client would have left it. Returns (router, cached_client,
    older_name).
    """
    _, do_manager = SyftboxManager.pair_with_mock_drive_service_connection(
        use_in_memory_cache=False,
        sync_automatically=False,
    )
    router = do_manager._connection_router
    cached_client = drive_cached_client_of(router.connections)
    router.upload_checkpoint(
        Checkpoint(email=do_manager.email, version=checkpoint_version)
    )

    folder_id = router.connections.owner_store_con._get_checkpoints_folder_id()
    older_name = f"{do_manager.email}-0.0.1-checkpoints"
    execute_with_retries(
        cached_client.client.drive_service.files().update(
            fileId=folder_id, body={"name": older_name}
        )
    )
    # The upgraded client starts without the cache of the earlier one.
    cached_client.reset_caches()
    return router, cached_client, older_name


def _checkpoints_folder_names(cached_client) -> list[str]:
    return [
        name
        for _, name in cached_client.client.find_folders(
            name_contains=[f"{cached_client.email}-", "-checkpoints"],
            parent_id=cached_client.get_syftbox_folder_id(),
        )
    ]


def test_an_adopted_folder_serves_a_checkpoint_from_an_earlier_client():
    # Version 1 is what the earliest clients wrote. The rename finds the folder
    # and the file still loads, as the current version.
    router, cached_client, older_name = _checkpoints_owner_with_version("1")

    checkpoint = router.get_latest_checkpoint()

    assert checkpoint is not None, "the adopted folder must still serve its files"
    assert isinstance(checkpoint, Checkpoint)
    assert _checkpoints_folder_names(cached_client) == [
        router.connections.owner_store_con._get_checkpoints_folder_name()
    ], "the read must go through the adopt, which renames the folder"
    assert older_name not in _checkpoints_folder_names(cached_client)


def test_an_adopted_folder_still_refuses_a_later_checkpoint(caplog):
    # The answer to "how do we know the renamed folder is in the right format":
    # the rename does not vouch for the content. A checkpoint from a later client
    # is refused inside an adopted folder exactly as it is anywhere else, and the
    # caller falls back to a download of all events.
    latest = own_state_registry.latest_version(CHECKPOINT_CANONICAL_NAME)
    router, cached_client, _ = _checkpoints_owner_with_version(str(int(latest) + 1))

    with caplog.at_level(logging.WARNING):
        assert router.get_latest_checkpoint() is None
    assert "Failed to load checkpoint" in caplog.text

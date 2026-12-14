"""DriveCache: the Drive folders and files that a Drive client knows, by id."""

from dataclasses import replace

from syft.sync.connections.drive.drive_cache import (
    DriveCache,
    DriveFileFilter,
    DriveFileMetadata,
)
from syft.sync.connections.drive.mock_drive_service import pair_with_mock_service
from tests.unit.test_drive_connections import _count_drive_calls

DO = "do@example.com"
DS = "ds@example.com"


def _folder(file_id: str, name: str, parent_id: str | None = None):
    return DriveFileMetadata(
        file_id=file_id,
        removed=False,
        name=name,
        owner_email=DO,
        is_folder=True,
        parent_id=parent_id,
    )


def test_find_matches_every_given_filter():
    cache = DriveCache()
    cache.add(_folder("syftbox", "SyftBox"))
    cache.add(
        _folder("inbox", "syft_datasite#0.1.0#ds@x.com#inbox#do@x.com", "syftbox")
    )
    cache.add(_folder("other", "syft_datasite#0.1.0#ds@x.com#inbox#do@x.com"))

    found = cache.find(
        DriveFileFilter(name_contains=("#inbox#",), parent_id="syftbox", owner_email=DO)
    )

    assert [f.file_id for f in found] == ["inbox"]


def test_removing_folder_drops_everything_inside():
    cache = DriveCache()
    cache.add(_folder("syftbox", "SyftBox"))
    cache.add(_folder("dataset", "dataset", "syftbox"))
    cache.add(_folder("subfolder", "subfolder", "dataset"))
    cache.add(_folder("file", "data.csv", "subfolder"))
    cache.add(_folder("sibling", "sibling", "syftbox"))

    cache.remove(["dataset"])

    assert [f.file_id for f in cache.find(DriveFileFilter())] == [
        "syftbox",
        "sibling",
    ]


def test_thread_copy_shares_found_ids(monkeypatch):
    do_cached_client, _ = pair_with_mock_service(DO, DS)
    thread_copy = do_cached_client.clone_for_thread()
    archive_folder_id = thread_copy.get_archive_folder_id(DS)

    calls = _count_drive_calls(monkeypatch)

    assert do_cached_client.get_archive_folder_id(DS) == archive_folder_id
    assert calls["list"] == 0


def test_excluded_owner_keeps_only_other_known_owners():
    cache = DriveCache()
    cache.add(_folder("mine", "a"))
    cache.add(replace(_folder("peer", "b"), owner_email=DS))
    cache.add(replace(_folder("unknown", "c"), owner_email=None))

    found = cache.find(DriveFileFilter(excluded_owner_email=DO))

    assert [f.file_id for f in found] == ["peer"]

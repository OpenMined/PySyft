"""Each entry of SYFT_peers.json carries its own version, and an unreadable
entry is logged.

The file is a flat map of peer email to entry, so a version cannot go at the top
level: every existing client reads a top-level key as an email. Each entry is a
versioned PeerRegistryEntry instead. syft 0.10.2 reads the state and the key
bundle of an entry and keeps its other fields when it writes, so it still works
on the same account.

The record itself is safe either way. A writer changes the entries it updates
and writes the rest of the raw map back, so a peer this client cannot read is not
erased for the other side.
"""

import logging
from unittest.mock import Mock, patch

from syft.sync.connections.drive.gdrive_client import GDriveClient
from syft.sync.connections.drive.drive_cached_client import DriveCachedClient
from syft.sync.connections.drive.drive_peering import DrivePeeringConnection
from syft.sync.peers.peer import PeerState
from syft.sync.platforms.gdrive_files_platform import GdriveFilesPlatform
from syft.sync.connections.naming import PEERS_META_KEY

PEER = "bob@example.com"


def _peering(peers_data):
    cached_client = DriveCachedClient(GDriveClient(Mock(), Mock), "alice@example.com")
    peering = DrivePeeringConnection(cached_client)
    peering._peers_json_cache = dict(peers_data)
    return peering


def _router(peering):
    router = Mock()
    router.connections.peering_con = peering
    router.connections.platform = GdriveFilesPlatform()
    from syft.sync.connections.connection_router import ConnectionRouter

    return ConnectionRouter.get_all_peers_from_json.__get__(router, ConnectionRouter)


def test_update_saves_versioned_entry():
    # An entry of syft 0.10.2: no version, no SyftBox id.
    peering = _peering({PEER: {"state": "requested_by_me"}})
    with (
        patch.object(
            DrivePeeringConnection, "_get_peers_file_id", return_value="file-id"
        ),
        patch.object(
            DriveCachedClient, "get_syftbox_folder_id", return_value="folder-id"
        ),
        patch.object(GDriveClient, "create_file_payload", return_value=(Mock(), None)),
    ):
        peering.update_peer_registry(PEER, "accepted", syftbox_id="box-1")

    assert peering._peers_json_cache[PEER] == {
        "canonical_name": "PeerRegistryEntry",
        "version": "2",
        "state": "accepted",
        "public_encryption_bundle": None,
        "syftbox_id": "box-1",
    }


def test_record_syftbox_ids_reads_and_writes_once():
    peers = ["bob@example.com", "carol@example.com", "dave@example.com"]
    peering = _peering({peer: {"state": "accepted"} for peer in peers})
    syftbox_id_by_peer = {peer: f"box-{peer}" for peer in peers}
    peers_data = dict(peering._peers_json_cache)

    with (
        patch.object(
            DrivePeeringConnection, "_download_peers_json", return_value=peers_data
        ) as download,
        patch.object(DrivePeeringConnection, "_write_peers_json") as write,
    ):
        peering.record_syftbox_ids(syftbox_id_by_peer)

    assert download.call_count == 1
    assert write.call_count == 1
    written = write.call_args.args[0]
    assert {peer: written[peer]["syftbox_id"] for peer in peers} == syftbox_id_by_peer


def test_the_reserved_entry_is_not_a_peer():
    # syft 0.10.2 writes the version of the file under the reserved key.
    peering = _peering(
        {
            PEERS_META_KEY: {"version": 1},
            PEER: {"state": "accepted"},
        }
    )
    peers = _router(peering)()
    assert [p.email for p in peers] == [PEER]


def test_a_known_state_loads():
    peering = _peering({PEER: {"state": "rejected"}})
    peers = _router(peering)()
    assert peers[0].state == PeerState.REJECTED


def test_an_unknown_state_is_skipped_and_logged(caplog):
    peering = _peering({PEER: {"state": "quarantined"}})
    with caplog.at_level(logging.WARNING, logger="syft"):
        peers = _router(peering)()
    assert peers == []
    assert any(PEER in r.getMessage() for r in caplog.records)
    assert any("quarantined" in r.getMessage() for r in caplog.records)


def test_unversioned_entry_loads_without_syftbox_id():
    # syft 0.10.2 and earlier saved entries without a version.
    peering = _peering({PEER: {"state": "accepted"}})
    peers = _router(peering)()
    assert [p.email for p in peers] == [PEER]
    assert peers[0].recorded_syftbox_id is None


def test_entry_of_later_version_skipped_and_logged(caplog):
    later_entry = {
        "canonical_name": "PeerRegistryEntry",
        "version": "99",
        "state": "accepted",
    }
    peering = _peering({PEER: later_entry})
    with caplog.at_level(logging.WARNING, logger="syft"):
        peers = _router(peering)()
    assert peers == []
    assert any(PEER in r.getMessage() for r in caplog.records)

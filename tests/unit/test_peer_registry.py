"""SYFT_peers.json is a versioned PeerRegistry. A file that syft 0.10.2 saved
loads as version 1, and a file of a later version raises."""

import json
from unittest.mock import Mock, patch

import pytest

from syft.sync.connections.connection_router import ConnectionRouter
from syft.sync.connections.drive.drive_cached_client import DriveCachedClient
from syft.sync.connections.drive.drive_peering import DrivePeeringConnection
from syft.sync.connections.drive.gdrive_client import GDriveClient
from syft.sync.connections.naming import PEERS_META_KEY
from syft.sync.peers.peer import PeerState
from syft.sync.peers.peer_registry import (
    PeerRegistry,
    PeerRegistryEntry,
    load_peer_registry,
)
from syft.sync.platforms.gdrive_files_platform import GdriveFilesPlatform

PEER = "bob@example.com"
BUNDLE = {"id": "did:syft:bob@example.com"}
# SYFT_peers.json as syft 0.10.2 saved it.
PEERS_FILE_0_10_2 = {
    PEER: {"state": "accepted", "public_encryption_bundle": BUNDLE},
    PEERS_META_KEY: {"version": 1},
}


def _peering(peer_registry: PeerRegistry) -> DrivePeeringConnection:
    cached_client = DriveCachedClient(GDriveClient(Mock(), Mock), "alice@example.com")
    peering = DrivePeeringConnection(cached_client)
    peering._peer_registry_cache = peer_registry
    return peering


def test_file_of_0_10_2_loads_without_syftbox_id():
    peer_registry = load_peer_registry(json.dumps(PEERS_FILE_0_10_2).encode())

    assert peer_registry.version == PeerRegistry().version
    assert peer_registry.peers == {
        PEER: PeerRegistryEntry(
            state=PeerState.ACCEPTED, public_encryption_bundle=BUNDLE
        )
    }


def test_file_of_later_version_raises():
    later_registry = {"canonical_name": "PeerRegistry", "version": "99", "peers": {}}
    with pytest.raises(ValueError):
        load_peer_registry(json.dumps(later_registry).encode())


def test_update_saves_latest_version():
    peer_registry = load_peer_registry(json.dumps(PEERS_FILE_0_10_2).encode())
    peering = _peering(peer_registry)
    with (
        patch.object(
            DrivePeeringConnection, "_get_peers_file_id", return_value="file-id"
        ),
        patch.object(
            DriveCachedClient, "get_syftbox_folder_id", return_value="folder-id"
        ),
        patch.object(
            GDriveClient, "create_file_payload", return_value=(Mock(), None)
        ) as create_file_payload,
    ):
        peering.update_peer_registry(PEER, "accepted", syftbox_id="box-1")

    saved_fields = json.loads(create_file_payload.call_args.args[0])
    assert saved_fields == {
        "canonical_name": "PeerRegistry",
        "version": "2",
        "peers": {
            PEER: {
                "state": "accepted",
                "public_encryption_bundle": BUNDLE,
                "syftbox_id": "box-1",
            }
        },
    }


def test_record_syftbox_ids_reads_and_writes_once():
    peer_emails = ["bob@example.com", "carol@example.com", "dave@example.com"]
    accepted_peers = {
        email: PeerRegistryEntry(state=PeerState.ACCEPTED) for email in peer_emails
    }
    peer_registry = PeerRegistry(peers=accepted_peers)
    syftbox_id_by_peer = {email: f"box-{email}" for email in peer_emails}

    with (
        patch.object(
            DrivePeeringConnection,
            "_download_peer_registry",
            return_value=peer_registry,
        ) as download,
        patch.object(DrivePeeringConnection, "_write_peer_registry") as write,
    ):
        _peering(PeerRegistry()).record_syftbox_ids(syftbox_id_by_peer)

    assert download.call_count == 1
    assert write.call_count == 1
    written_registry = write.call_args.args[0]
    recorded_ids = {
        email: entry.syftbox_id for email, entry in written_registry.peers.items()
    }
    assert recorded_ids == syftbox_id_by_peer


def test_peers_built_with_recorded_syftbox_id():
    entry = PeerRegistryEntry(state=PeerState.REJECTED, syftbox_id="box-1")
    router = Mock()
    router.connections.peering_con = _peering(PeerRegistry(peers={PEER: entry}))
    router.connections.platform = GdriveFilesPlatform()

    peers = ConnectionRouter.get_all_peers_from_json(router)

    assert [(p.email, p.state, p.recorded_syftbox_id) for p in peers] == [
        (PEER, PeerState.REJECTED, "box-1")
    ]

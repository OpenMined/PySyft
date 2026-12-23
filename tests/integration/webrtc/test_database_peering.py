"""FirebaseDatabasePeeringConnection on the Firebase emulators."""

import socket
from dataclasses import replace
from pathlib import Path

import pytest

from syft.sync.connections.exceptions import ConnectionUnavailableError
from syft.sync.connections.webrtc.firebase.database import FirebaseDatabaseClient
from syft.sync.connections.webrtc.firebase.database_peering import (
    FirebaseDatabasePeeringConfig,
    FirebaseDatabasePeeringConnection,
    peer_info_path,
)
from syft.sync.encryption_policy import EncryptionPolicy
from syft.sync.peers.peer import PeerState
from syft.sync.syftbox_manager import SyftboxManager
from syft.sync.version.exceptions import UnreadablePeerInfoError
from syft.sync.version.peer_info import PeerInfo
from syft.sync.version.version_info import VersionInfo
from tests.integration.webrtc.firebase_emulators import (
    EMULATOR_HOST,
    EMULATOR_PROJECT,
    sign_in_database,
    sign_in,
)

DO = "do@example.com"
DS = "ds@example.com"

pytestmark = pytest.mark.usefixtures("firebase_emulators")


def sign_in_database_peering(
    email: str, syftbox_folder: Path
) -> FirebaseDatabasePeeringConnection:
    config = FirebaseDatabasePeeringConfig(email)
    return FirebaseDatabasePeeringConnection(
        config, sign_in_database(email, syftbox_folder)
    )


def test_peering_flow_exchanges_key_bundles():
    do_config, ds_config = SyftboxManager._mock_pair_configs(encryption=True)
    do_connections, ds_connections = SyftboxManager._mock_drive_connections(
        do_config, ds_config
    )
    do_peering = sign_in_database_peering(do_config.email, do_config.syftbox_folder)
    ds_peering = sign_in_database_peering(ds_config.email, ds_config.syftbox_folder)

    ds_manager, do_manager = SyftboxManager._test_pair(
        do_config,
        do_connections.model_copy(update={"peering_con": do_peering}),
        ds_config,
        ds_connections.model_copy(update={"peering_con": ds_peering}),
        add_peers=True,
    )

    do_peer = do_manager.peer_manager.get_cached_peer(ds_manager.email)
    ds_peer = ds_manager.peer_manager.get_cached_peer(do_manager.email)
    assert do_peer.state == ds_peer.state == PeerState.ACCEPTED
    assert do_manager._peer_store.has_peer_bundle(ds_manager.email)
    assert ds_manager._peer_store.has_peer_bundle(do_manager.email)


def test_new_peer_info_reaches_accepted_peer(tmp_path):
    do = sign_in_database_peering(DO, tmp_path / "do")
    ds = sign_in_database_peering(DS, tmp_path / "ds")
    old_info = PeerInfo(
        version_info=VersionInfo.current(), encryption_policy=EncryptionPolicy.OPTIONAL
    )
    do.open_channels(DS)
    do.grant_peer_info_read(DS, old_info)
    new_info = old_info.model_copy(
        update={"encryption_policy": EncryptionPolicy.REQUIRED}
    )

    do.publish_peer_info(new_info)

    assert ds.read_peer_info(DO) == new_info


def test_incoming_peer_requests_skip_decided_peers(tmp_path):
    do = sign_in_database_peering(DO, tmp_path / "do")
    sign_in_database_peering(DS, tmp_path / "ds").open_channels(DO)
    assert do.incoming_peer_requests() == [DS]

    do.update_peer_registry(DS, PeerState.REJECTED.value)
    assert do.incoming_peer_requests() == []


def test_unreachable_database_raises_connection_unavailable(tmp_path):
    with socket.socket() as unused:
        unused.bind((EMULATOR_HOST, 0))
        port = unused.getsockname()[1]
    project = replace(EMULATOR_PROJECT, database_url=f"http://{EMULATOR_HOST}:{port}")
    database = FirebaseDatabaseClient(project, sign_in(DO, tmp_path))
    peering = FirebaseDatabasePeeringConnection(
        FirebaseDatabasePeeringConfig(DO), database
    )

    with pytest.raises(ConnectionUnavailableError):
        peering.incoming_peer_requests()


def test_peer_registry_reads_from_other_machine(tmp_path):
    bundle = {"identity_key": {"kty": "OKP", "x": "abc"}}
    sign_in_database_peering(DO, tmp_path / "laptop").update_peer_registry(
        DS, PeerState.ACCEPTED.value, bundle
    )

    other_machine = sign_in_database_peering(DO, tmp_path / "desktop")

    peer_registry = other_machine.read_peer_registry()
    assert peer_registry[DS] == {
        "state": PeerState.ACCEPTED.value,
        "public_encryption_bundle": bundle,
    }


def test_delete_peer_registry_clears_entries(tmp_path):
    do = sign_in_database_peering(DO, tmp_path / "do")
    do.update_peer_registry(DS, PeerState.ACCEPTED.value)

    do.delete_peer_registry()

    assert do.read_peer_registry() == {}


def test_unreadable_peer_info_raises_unreadable_error(tmp_path):
    sign_in_database(DO, tmp_path / "do").put(peer_info_path(DO, DS), "{not json")

    with pytest.raises(UnreadablePeerInfoError):
        sign_in_database_peering(DS, tmp_path / "ds").read_peer_info(DO)

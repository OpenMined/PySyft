"""DatabasePeeringConnection on the Firebase emulators."""

import json
import socket
import time
import urllib.request
from dataclasses import replace
from pathlib import Path

import pytest

from syft.sync.connections.exceptions import ConnectionUnavailableError
from syft.sync.connections.webrtc.firebase import key_attestation
from syft.sync.connections.webrtc.firebase.auth import (
    ConsentAnswer,
    FirebaseSession,
    firebase_session_path,
    key_attestation_path,
    load_key_attestation,
    load_refresh_token,
    sign_in_with_google,
)
from syft.sync.connections.webrtc.firebase.database import RealtimeDatabase
from syft.sync.connections.webrtc.firebase.database_peering import (
    DatabasePeeringConfig,
    DatabasePeeringConnection,
    bundle_json_of,
    key_record_path,
    peer_info_path,
)
from syft.sync.connections.webrtc.firebase.key_attestation import (
    BUNDLE_FIELD,
    KeyAttestationError,
    own_project_attestor,
)
from syft.sync.encryption_policy import EncryptionPolicy
from syft.sync.peers.peer import PeerState
from syft.sync.peers.peer_store import PeerStore, datasite_crypto_keys_path
from syft.sync.syftbox_manager import SyftboxManager
from syft.sync.version.exceptions import UnreadablePeerInfoError
from syft.sync.version.peer_info import PeerInfo
from syft.sync.version.version_info import VersionInfo
from tests.integration.webrtc.firebase_emulators import (
    DATABASE_EMULATOR,
    EMULATOR_HOST,
    EMULATOR_PROJECT,
    GOOGLE,
    PROJECT_ID,
    database_of,
    sign_in,
)
from tests.unit.webrtc.fake_google import TOKEN_LIFETIME_SECONDS

DO = "do@example.com"
DS = "ds@example.com"

pytestmark = pytest.mark.usefixtures("firebase_emulators")


def peering_of(
    email: str, syftbox_folder: Path, database: RealtimeDatabase
) -> DatabasePeeringConnection:
    """The peering connection of ``email``, who signed in with the keys in
    ``syftbox_folder``."""
    attestation = load_key_attestation(key_attestation_path(syftbox_folder, PROJECT_ID))
    config = DatabasePeeringConfig(email, syftbox_folder, attestation)
    return DatabasePeeringConnection(
        config, database, own_project_attestor(attestation)
    )


def database_peering(email: str, syftbox_folder: Path) -> DatabasePeeringConnection:
    return peering_of(email, syftbox_folder, database_of(email, syftbox_folder))


def own_bundle_json(email: str, syftbox_folder: Path) -> str:
    store = PeerStore.create(email, datasite_crypto_keys_path(syftbox_folder, email))
    return bundle_json_of(store.get_public_bundle())


def write_as_project_admin(path: str, value: object) -> None:
    """Write ``value`` past the rules, as an admin of the project can."""
    url = f"{DATABASE_EMULATOR}/{path}.json?ns={EMULATOR_PROJECT.database_namespace}"
    request = urllib.request.Request(
        url,
        data=json.dumps(value).encode(),
        headers={"Authorization": "Bearer owner"},
        method="PUT",
    )
    urllib.request.urlopen(request).close()


def test_peering_flow_exchanges_key_bundles():
    do_config, ds_config = SyftboxManager._mock_pair_configs(encryption=True)
    do_connections, ds_connections = SyftboxManager._mock_drive_connections(
        do_config, ds_config
    )
    do_peering = database_peering(do_config.email, do_config.syftbox_folder)
    ds_peering = database_peering(ds_config.email, ds_config.syftbox_folder)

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
    do = database_peering(DO, tmp_path / "do")
    ds = database_peering(DS, tmp_path / "ds")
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


def test_incoming_requests_skip_decided_peers(tmp_path):
    do = database_peering(DO, tmp_path / "do")
    database_peering(DS, tmp_path / "ds").open_channels(DO)
    assert do.incoming_requests() == [DS]

    do.update_peer_registry(DS, PeerState.REJECTED.value)
    assert do.incoming_requests() == []


def test_unreachable_database_raises_connection_unavailable(tmp_path):
    with socket.socket() as unused:
        unused.bind((EMULATOR_HOST, 0))
        port = unused.getsockname()[1]
    project = replace(EMULATOR_PROJECT, database_url=f"http://{EMULATOR_HOST}:{port}")
    peering = peering_of(DO, tmp_path, RealtimeDatabase(project, sign_in(DO, tmp_path)))

    with pytest.raises(ConnectionUnavailableError):
        peering.incoming_requests()


def test_incoming_request_keeps_peer_list_spelling(tmp_path):
    ds = database_peering(DS, tmp_path / "ds")
    ds.update_peer_registry(DO.upper(), PeerState.REQUESTED_BY_ME.value)

    database_peering(DO, tmp_path / "do").open_channels(DS)

    assert ds.incoming_requests() == [DO.upper()]


def test_unreadable_peer_info_raises_unreadable_error(tmp_path):
    database_of(DO, tmp_path / "do").put(peer_info_path(DO, DS), "{not json")

    with pytest.raises(UnreadablePeerInfoError):
        database_peering(DS, tmp_path / "ds").read_peer_info(DO)


def test_bundle_swapped_by_project_admin_is_refused(tmp_path):
    do = database_peering(DO, tmp_path / "do")
    ds = database_peering(DS, tmp_path / "ds")
    ds.publish_key_bundle(DO, own_bundle_json(DS, tmp_path / "ds"))
    record = database_of(DO, tmp_path / "do").get(key_record_path(DS))
    other_bundle = PeerStore.create(
        DS, tmp_path / "other_keys.json"
    ).get_public_bundle()

    write_as_project_admin(
        key_record_path(DS), {**record, BUNDLE_FIELD: json.dumps(other_bundle)}
    )

    with pytest.raises(KeyAttestationError, match="does not commit to the bundle"):
        do.read_peer_key_bundle(DS)


def test_key_record_waits_until_pk_token_expires(tmp_path, monkeypatch):
    store = PeerStore.create(DS, datasite_crypto_keys_path(tmp_path, DS))
    signed_in_at = time.time()

    def fresh_consent(nonce: str) -> ConsentAnswer:
        pk_token = GOOGLE.pk_token(
            DS,
            nonce,
            iat=int(signed_in_at),
            exp=int(signed_in_at) + TOKEN_LIFETIME_SECONDS,
        )
        return ConsentAnswer(
            f"http://localhost#id_token={pk_token}&providerId=google.com", ""
        )

    sign_in_with_google(EMULATOR_PROJECT, store, tmp_path, fresh_consent)
    session_path = firebase_session_path(tmp_path, PROJECT_ID)
    session = FirebaseSession(
        EMULATOR_PROJECT, session_path, load_refresh_token(session_path)
    )
    ds = peering_of(DS, tmp_path, RealtimeDatabase(EMULATOR_PROJECT, session))
    ds.publish_key_bundle(DO, own_bundle_json(DS, tmp_path))
    assert ds.read_own_key_bundle(DO) is None

    expired_at = signed_in_at + 2 * TOKEN_LIFETIME_SECONDS
    monkeypatch.setattr(key_attestation.time, "time", lambda: expired_at)
    ds.maybe_publish_key_bundle()

    assert ds.read_own_key_bundle(DO) == own_bundle_json(DS, tmp_path)


def test_record_of_other_keys_is_not_replaced(tmp_path):
    first_machine, second_machine = tmp_path / "first", tmp_path / "second"
    first = database_peering(DS, first_machine)
    first.publish_key_bundle(DO, own_bundle_json(DS, first_machine))
    # The same account on a machine with new keys.
    second = database_peering(DS, second_machine)

    with pytest.raises(ValueError, match="already has a key"):
        second.maybe_publish_key_bundle()

    assert first.read_own_key_bundle(DO) == own_bundle_json(DS, first_machine)


def test_old_bundle_string_in_own_record_names_remedy(tmp_path):
    ds = database_peering(DS, tmp_path)
    write_as_project_admin(key_record_path(DS), own_bundle_json(DS, tmp_path))

    with pytest.raises(KeyAttestationError, match="a project admin must delete"):
        ds.maybe_publish_key_bundle()

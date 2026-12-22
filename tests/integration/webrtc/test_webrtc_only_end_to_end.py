"""A DO and a DS in WebRTC mode: peering through the Realtime Database on the
Firebase emulators, and messages over real WebRTC on this machine. No Google Drive,
mock or real, takes part."""

import logging
import time

import pytest

from syft.sync.connections.config import ConnectionRouterConfig
from syft.sync.connections.webrtc.firebase.database_peering import (
    peer_registry_path,
)
from syft.sync.syftbox_manager import SyftboxManager
from tests.integration.webrtc.firebase_emulators import (
    EMULATOR_CONFIG,
    sign_in_database,
    end_stream,
    sign_in,
)
from tests.integration.webrtc.utils import close, flush, p2p_of
from tests.unit.test_sync_manager import path_for_job
from tests.unit.utils import grant_job_inbox_access

# Time for the stream thread to see that its connection is gone.
STREAM_END_SECONDS = 2

pytestmark = pytest.mark.usefixtures("firebase_emulators")


def build_webrtc_only_pair(add_peers: bool) -> tuple[SyftboxManager, SyftboxManager]:
    """(ds_manager, do_manager), built only from a WebRTCConfig."""
    router_config = ConnectionRouterConfig.one_connection(EMULATOR_CONFIG)
    do_config, ds_config = SyftboxManager._mock_pair_configs(use_in_memory_cache=False)
    do_config = do_config.model_copy(update={"connection_router_config": router_config})
    ds_config = ds_config.model_copy(update={"connection_router_config": router_config})
    sign_in(do_config.email, do_config.syftbox_folder)
    sign_in(ds_config.email, ds_config.syftbox_folder)
    return SyftboxManager._test_pair(
        do_config,
        SyftboxManager._connections_from_config(do_config),
        ds_config,
        SyftboxManager._connections_from_config(ds_config),
        add_peers=add_peers,
    )


@pytest.fixture
def webrtc_only_pair():
    """(ds_manager, do_manager), peered."""
    ds_manager, do_manager = build_webrtc_only_pair(add_peers=True)
    yield ds_manager, do_manager
    close(ds_manager, do_manager)


def test_job_and_result_go_over_webrtc_with_no_drive(webrtc_only_pair):
    ds_manager, do_manager = webrtc_only_pair
    grant_job_inbox_access(do_manager, ds_manager.email)
    job_path = path_for_job(do_manager.email, ds_manager.email)

    ds_manager._send_file_change(job_path, "Hello, world!")
    flush(ds_manager)
    do_manager.sync()

    assert (do_manager.syftbox_folder / job_path).read_text() == "Hello, world!"

    datasite_do = do_manager.syftbox_folder / do_manager.email
    do_manager.datasite_owner_syncer.perm_context.open("results/").grant_read_access(
        ds_manager.email
    )
    (datasite_do / "results" / "result.txt").write_text("I am a result")
    do_manager.sync()
    flush(do_manager)
    ds_manager.sync()

    result_on_ds = ds_manager.syftbox_folder / do_manager.email / "results/result.txt"
    assert result_on_ds.read_text() == "I am a result"


def test_do_accepting_with_add_peer_gets_ds_job():
    ds_manager, do_manager = build_webrtc_only_pair(add_peers=False)
    try:
        ds_manager.add_peer(do_manager.email, sync=False)
        do_manager.load_peers()
        do_manager.add_peer(ds_manager.email, sync=False)
        ds_manager.load_peers()
        grant_job_inbox_access(do_manager, ds_manager.email)
        job_path = path_for_job(do_manager.email, ds_manager.email)

        ds_manager._send_file_change(job_path, "Hello, world!")
        flush(ds_manager)
        do_manager.sync()

        assert (do_manager.syftbox_folder / job_path).read_text() == "Hello, world!"
    finally:
        close(ds_manager, do_manager)


def test_sync_finishes_pass_and_logs_ended_session(webrtc_only_pair, caplog):
    ds_manager, do_manager = webrtc_only_pair
    grant_job_inbox_access(do_manager, ds_manager.email)
    job_path = path_for_job(do_manager.email, ds_manager.email)
    ds_manager._send_file_change(job_path, "Hello, world!")
    flush(ds_manager)
    end_stream(p2p_of(do_manager)._peer_connections.signaling)
    time.sleep(STREAM_END_SECONDS)

    with caplog.at_level(logging.ERROR):
        do_manager.sync()

    assert "signaling session ended" in caplog.text

    assert (do_manager.syftbox_folder / job_path).read_text() == "Hello, world!"


def test_delete_syftbox_deletes_peer_registry_in_firebase(webrtc_only_pair, tmp_path):
    ds_manager, do_manager = webrtc_only_pair
    database = sign_in_database(do_manager.email, tmp_path)
    registry_path = peer_registry_path(do_manager.email)
    assert database.get(registry_path) is not None

    do_manager.delete_syftbox(broadcast_delete_events=False)

    assert database.get(registry_path) is None

"""A webrtc_only DO keeps no owner state, and restarts from its local caches."""

import pytest

from syft.sync.connections.config import ConnectionRouterConfig
from syft.sync.connections.noop_owner_store import NoopOwnerStoreConnection
from syft.sync.connections.webrtc.webrtc_config import WebRTCConfig
from syft.sync.syftbox_manager import SyftboxManager, SyftboxManagerConfig

EMAIL = "do@example.com"
WEBRTC_ONLY_ROUTER_CONFIG = ConnectionRouterConfig.one_connection(
    WebRTCConfig(firebase_project_id="syft-test", firebase_api_key="k")
)


def test_webrtc_only_config_keeps_no_owner_state():
    config = SyftboxManagerConfig.for_jupyter(
        EMAIL, WEBRTC_ONLY_ROUTER_CONFIG, has_do_role=True
    )

    assert config.persist_owner_state is False
    assert config.datasite_owner_syncer_config.persist_owner_state is False


def test_webrtc_only_config_with_owner_state_raises():
    with pytest.raises(ValueError, match="keeps no owner state"):
        SyftboxManagerConfig.for_jupyter(
            EMAIL, WEBRTC_ONLY_ROUTER_CONFIG, has_do_role=True, persist_owner_state=True
        )


def test_do_without_owner_store_restarts_from_local_caches():
    do_config, ds_config = SyftboxManager._mock_pair_configs(
        use_in_memory_cache=False, persist_owner_state=False
    )
    do_connections, ds_connections = SyftboxManager._mock_drive_connections(
        do_config, ds_config
    )
    do_connections = do_connections.model_copy(
        update={"owner_store_con": NoopOwnerStoreConnection()}
    )
    ds_manager, do_manager = SyftboxManager._test_pair(
        do_config, do_connections, ds_config, ds_connections, add_peers=True
    )
    do_syncer = do_manager.datasite_owner_syncer
    do_syncer.perm_context.open(".").grant_write_access(ds_manager.email)
    ds_manager._send_file_change(f"{do_manager.email}/test1.txt", "Content 1")
    ds_manager._send_file_change(f"{do_manager.email}/test2.txt", "Content 2")
    do_manager.sync()

    restarted_do = SyftboxManager.from_config(do_config, do_connections)

    restarted_cache = restarted_do.datasite_owner_syncer.event_cache
    assert restarted_cache.file_hashes == do_syncer.event_cache.file_hashes

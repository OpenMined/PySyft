"""A DO and a DS in the webrtc_with_drive mode: messages over real WebRTC on
this machine, peering through the Realtime Database on the Firebase emulators,
and the stores and the collections on a mock Google Drive."""

import pytest

from syft.sync.connections.config import ConnectionRouterConfig
from syft.sync.connections.drive import mock_drive_service
from syft.sync.connections.drive.drive_cached_client import DriveCachedClient
from syft.sync.connections.drive.drive_connections import drive_cached_client_of
from syft.sync.connections.drive.grdrive_config import GdriveConnectionConfig
from syft.sync.login import _verify_token_matches_email
from syft.sync.sync.collection_spec import CollectionSyncSpec
from syft.sync.syftbox_manager import SyftboxManager, SyftboxManagerConfig
from tests.integration.webrtc.firebase_emulators import EMULATOR_CONFIG, sign_in
from tests.integration.webrtc.utils import close, flush
from tests.unit.test_sync_manager import path_for_job
from tests.unit.utils import (
    TEST_COLLECTION_PREFIX,
    TEST_COLLECTION_SUBPATH,
    grant_job_inbox_access,
)

COLLECTION_SPECS = [
    CollectionSyncSpec.public(TEST_COLLECTION_PREFIX, TEST_COLLECTION_SUBPATH)
]
COLLECTION_TAG = "my_collection"
COLLECTION_HASH = "hash-of-my-collection"
COLLECTION_FILES = {"data.yaml": b"name: my_collection"}

pytestmark = pytest.mark.usefixtures("firebase_emulators")


def webrtc_with_drive_config(config: SyftboxManagerConfig) -> SyftboxManagerConfig:
    drive_config = GdriveConnectionConfig(email=config.email)
    router_config = ConnectionRouterConfig.webrtc_with_drive(
        EMULATOR_CONFIG, drive_config
    )
    return config.model_copy(update={"connection_router_config": router_config})


@pytest.fixture
def webrtc_with_drive_pair(monkeypatch):
    """(ds_manager, do_manager), peered, each built from its config, with a mock
    Drive in place of Google Drive."""
    do_config, ds_config = SyftboxManager._mock_pair_configs(
        use_in_memory_cache=False, collection_specs=COLLECTION_SPECS
    )
    do_config, ds_config = (
        webrtc_with_drive_config(do_config),
        webrtc_with_drive_config(ds_config),
    )
    sign_in(do_config.email, do_config.syftbox_folder)
    sign_in(ds_config.email, ds_config.syftbox_folder)
    do_cached_client, ds_cached_client = mock_drive_service.pair_with_mock_service(
        do_config.email, ds_config.email
    )
    cached_client_by_email = {
        do_config.email: do_cached_client,
        ds_config.email: ds_cached_client,
    }
    monkeypatch.setattr(
        DriveCachedClient,
        "from_config",
        classmethod(
            lambda cls, drive_config: cached_client_by_email[drive_config.email]
        ),
    )
    ds_manager, do_manager = SyftboxManager._test_pair(
        do_config,
        SyftboxManager._connections_from_config(do_config),
        ds_config,
        SyftboxManager._connections_from_config(ds_config),
        add_peers=True,
    )
    yield ds_manager, do_manager
    close(ds_manager, do_manager)


def test_job_over_webrtc_and_collection_over_drive(webrtc_with_drive_pair):
    ds_manager, do_manager = webrtc_with_drive_pair
    grant_job_inbox_access(do_manager, ds_manager.email)
    job_path = path_for_job(do_manager.email, ds_manager.email)

    ds_manager._send_file_change(job_path, "Hello, world!")
    flush(ds_manager)
    do_manager.sync()

    assert (do_manager.syftbox_folder / job_path).read_text() == "Hello, world!"

    publish_collection(do_manager, ds_manager.email)
    ds_manager.sync()

    collection_folder = TEST_COLLECTION_SUBPATH / COLLECTION_TAG
    collection_on_ds = ds_manager.syftbox_folder / do_manager.email / collection_folder
    assert (collection_on_ds / "data.yaml").read_bytes() == b"name: my_collection"


def test_ds_finds_collection_while_search_hides_shared_files(webrtc_with_drive_pair):
    ds_manager, do_manager = webrtc_with_drive_pair
    connections = ds_manager._connection_router.connections
    drive_service = drive_cached_client_of(connections).client.drive_service
    drive_service._backing_store.search_hides_shared_files = True

    publish_collection(do_manager, ds_manager.email)
    ds_manager.sync()

    collection_folder = TEST_COLLECTION_SUBPATH / COLLECTION_TAG
    collection_on_ds = ds_manager.syftbox_folder / do_manager.email / collection_folder
    assert (collection_on_ds / "data.yaml").read_bytes() == b"name: my_collection"


def publish_collection(do_manager: SyftboxManager, ds_email: str) -> None:
    """Publish a collection on the DO's Drive and share it with the DS, as
    syft-datasets does for a dataset."""
    router = do_manager._connection_router
    collection = (TEST_COLLECTION_PREFIX, COLLECTION_TAG, COLLECTION_HASH)
    router.owner_create_collection_folder(*collection, do_manager.email)
    router.owner_upload_collection_files(*collection, COLLECTION_FILES)
    router.owner_share_collection(*collection, [ds_email])


def test_webrtc_with_drive_checks_drive_account(webrtc_with_drive_pair):
    ds_manager, _ = webrtc_with_drive_pair
    connections = ds_manager._connection_router.connections
    drive_service = drive_cached_client_of(connections).client.drive_service
    drive_service._current_user = "someone-else@gmail.com"

    with pytest.raises(ValueError, match="someone-else@gmail.com"):
        _verify_token_matches_email(ds_manager)

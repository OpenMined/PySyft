from time import sleep
import pytest
from unittest.mock import patch

from tests.integration.utils import (
    EMAIL_DO,
    EMAIL_DS,
    token_path_do,
    token_path_ds,
)
from syft.sync.events.file_change_event import FileChangeEventsMessageFileName
from syft.sync.syftbox_manager import SyftboxManager
from tests.integration.with_unit_coverage.utils import is_mock_mode
from tests.unit.utils import grant_job_inbox_access, memory_checkpoint_state_folder


@pytest.mark.skipif(is_mock_mode(), reason="Pagination test requires real GDrive")
@pytest.mark.flaky(reruns=3, reruns_delay=2)
@pytest.mark.usefixtures("setup_delete_syftboxes")
def test_pagination_and_early_termination():
    """Test pagination with small page size and early termination with since_timestamp"""
    from syft.sync.connections.drive.drive_cached_client import DriveCachedClient

    manager_ds, manager_do = SyftboxManager._pair_with_google_drive_testing_connection(
        do_email=EMAIL_DO,
        ds_email=EMAIL_DS,
        do_token_path=token_path_do,
        ds_token_path=token_path_ds,
    )
    grant_job_inbox_access(manager_do, EMAIL_DS)

    # Send 2 initial file changes
    for i in range(2):
        manager_ds._send_file_change(
            f"{EMAIL_DO}/app_data/job/inbox/{EMAIL_DS}/job_{i}.job", f"Job {i}"
        )
        sleep(0.3)

    sleep(1)

    # Test pagination with small page size
    original_method = DriveCachedClient.get_file_metadatas_from_folder

    def get_files_page_size_2(self, folder_id, since_timestamp=None, page_size=100):
        return original_method(self, folder_id, since_timestamp, page_size=2)

    with patch.object(
        DriveCachedClient,
        "get_file_metadatas_from_folder",
        get_files_page_size_2,
    ):
        manager_do.sync()

    initial_events = manager_do.datasite_owner_syncer.event_cache.get_cached_events()
    assert len(initial_events) == 2

    # Use the latest processed event as checkpoint
    checkpoint_timestamp = initial_events[-1].timestamp

    sleep(2)

    # Send 2 more file changes
    for i in range(2, 4):
        manager_ds._send_file_change(
            f"{EMAIL_DO}/app_data/job/inbox/{EMAIL_DS}/job_{i}.job", f"Job {i}"
        )
        sleep(0.5)

    sleep(2)
    manager_do.sync()

    # Test early termination
    connection_router = (
        manager_ds.datasite_watcher_syncer.datasite_watcher_cache.connection_router
    )

    after = FileChangeEventsMessageFileName(timestamp=checkpoint_timestamp)
    checkpoint_state_folder = memory_checkpoint_state_folder(EMAIL_DO)
    new_messages = [
        raw
        for raw, _ in connection_router.watcher_receive_events_messages(
            EMAIL_DO, checkpoint_state_folder, after=after.as_string()
        )
    ]

    new_message_timestamps = [
        FileChangeEventsMessageFileName.from_string(raw.msg_id).timestamp
        for raw in new_messages
    ]
    assert all(t > checkpoint_timestamp for t in new_message_timestamps)
    assert len(new_messages) == 2

"""
Integration tests that have near-duplicate unit test coverage.

These tests verify the same logic as their unit test counterparts but use
real Google Drive connections instead of mocked connections.

Unit test equivalents:
- test_google_drive_connection_syncing -> test_in_memory_connection_syncing
- test_google_drive_files -> test_file_connections
- test_datasets -> test_datasets
- test_datasets_shared_with_any -> test_datasets_shared_with_any
- test_jobs -> test_jobs
- test_file_deletion_do_to_ds -> test_file_deletion_do_to_ds
- test_api_policies -> test_api_policies_allow_block_and_show (syft-rds)
- test_ds_removes_do_that_deleted_syftbox -> same name in
  tests/unit/test_peer_removal.py
"""

from syft_datasets import Dataset
from syft_datasets.dataset_manager import DATASET_COLLECTION_PREFIX
import os
from pathlib import Path
import time
import json
from time import sleep
import pytest
from syft.sync.utils.waiting import poll_until
from syft_bg.api import create_api_from_job
from syft_bg.approve.handlers.job import ApprovedJobHandler
from syft.sync.syftbox_manager import TEST_PAIR_POLL_INTERVAL
from tests.unit.utils import create_tmp_dataset_files, grant_job_inbox_access
from tests.integration.with_unit_coverage.utils import (
    create_rds_test_pair,
    create_test_pair,
    is_mock_mode,
)


def path_for_job(do_email: str, ds_email: str, filename: str = "test.job") -> str:
    """Return the correct path for DS to submit a job file to DO."""
    return f"{do_email}/app_data/job/inbox/{ds_email}/{filename}"


SYFT_DIR = Path(__file__).parent.parent.parent.parent
CREDENTIALS_DIR = SYFT_DIR / "credentials"

FILE_DO = os.environ.get("ai_audit_credentials_fname_do", "token_do.json")
EMAIL_DO = os.environ.get("AI_AUDIT_EMAIL_DO", "do@test.com")

FILE_DS = os.environ.get("ai_audit_credentials_fname_ds", "token_ds.json")
EMAIL_DS = os.environ.get("AI_AUDIT_EMAIL_DS", "ds@test.com")
# The changes feed shows a dataset a peer shared within seconds.
DATASET_WAIT_TIMEOUT = 30
DATASET_POLL_INTERVAL = 1

token_path_do = CREDENTIALS_DIR / FILE_DO
token_path_ds = CREDENTIALS_DIR / FILE_DS

# Drive lists a change some time after the write.
POLL_TIMEOUT = 60
POLL_INTERVAL = 1


def _poll(check, what: str):
    """Call ``check`` until it returns a value that is not None."""
    result = poll_until(check, time.monotonic() + POLL_TIMEOUT, POLL_INTERVAL)
    assert result is not None, f"Timed out after {POLL_TIMEOUT}s waiting for {what}"
    return result


@pytest.mark.flaky(reruns=3, reruns_delay=2)
@pytest.mark.usefixtures("setup_delete_syftboxes")
def test_google_drive_connection_syncing():
    manager_ds, manager_do = create_test_pair(
        do_email=EMAIL_DO,
        ds_email=EMAIL_DS,
        do_token_path=token_path_do,
        ds_token_path=token_path_ds,
    )

    grant_job_inbox_access(manager_do, EMAIL_DS)

    # this calls connection.send_propose_file_change_message via callbacks
    if not is_mock_mode():
        sleep(1)
    start_time = time.time()
    manager_ds._send_file_change(
        path_for_job(EMAIL_DO, EMAIL_DS, "my.job"), "Hello, world!"
    )
    end_time_sending = time.time()
    print(f"Time taken to send message: {end_time_sending - start_time} seconds")

    # wait for the message to be sent, this is not always needed
    sleep(1)

    # this is just for timing purposes, you can ignore it
    # continuing with the test

    manager_do.datasite_owner_syncer.sync(peer_emails=[EMAIL_DS])
    assert len(manager_do.datasite_owner_syncer.event_cache.get_cached_events()) > 0

    manager_ds.sync()

    watcher_cache = manager_ds.datasite_watcher_syncer.datasite_watcher_cache
    assert watcher_cache.rolling_state_per_peer[manager_do.email].events
    # The DS archived what it read, which Drive allows for files the DO owns.
    router_do = manager_do._connection_router
    assert router_do.owner_get_outbox_file_metadatas(EMAIL_DS) == []


@pytest.mark.flaky(reruns=3, reruns_delay=2)
@pytest.mark.usefixtures("setup_delete_syftboxes")
def test_google_drive_files():
    manager_ds, manager_do = create_test_pair(
        do_email=EMAIL_DO,
        ds_email=EMAIL_DS,
        do_token_path=token_path_do,
        ds_token_path=token_path_ds,
        use_in_memory_cache=False,
    )

    manager_do.datasite_owner_syncer.perm_context.open(".").grant_write_access(
        manager_ds.email
    )

    # syftbox_dir / EMAIL_DO
    datasite_dir_do = (
        manager_do.datasite_owner_syncer.event_cache.file_connection.base_dir
    )

    # syftbox_dir (ds)
    syftbox_dir_ds = manager_ds.datasite_watcher_syncer.datasite_watcher_cache.file_connection.base_dir

    assert datasite_dir_do != syftbox_dir_ds

    job_path = f"app_data/job/inbox/{EMAIL_DS}/test.job"
    job_send_path = f"{EMAIL_DO}/{job_path}"

    manager_ds._send_file_change(job_send_path, "This is a job")
    sleep(1)

    manager_do.sync()

    assert (datasite_dir_do / job_path).exists()

    result_rel_path = "test_result.result"
    result_path = datasite_dir_do / result_rel_path
    result_path.parent.mkdir(parents=True, exist_ok=True)
    with open(result_path, "w") as f:
        f.write("I am a result")

    manager_do.sync()
    sleep(1)

    manager_ds.sync()

    assert (syftbox_dir_ds / EMAIL_DO / result_rel_path).exists()


@pytest.mark.flaky(reruns=3, reruns_delay=2)
@pytest.mark.usefixtures("setup_delete_syftboxes")
def test_datasets():
    ds_manager, do_manager = create_rds_test_pair(
        do_email=EMAIL_DO,
        ds_email=EMAIL_DS,
        do_token_path=token_path_do,
        ds_token_path=token_path_ds,
        use_in_memory_cache=False,
    )

    mock_dset_path, private_dset_path, readme_path = create_tmp_dataset_files()
    do_manager.create_dataset(
        name="my dataset",
        mock_path=mock_dset_path,
        private_path=private_dset_path,
        summary="This is a summary",
        readme_path=readme_path,
        tags=["tag1", "tag2"],
        users=[ds_manager.email],
    )

    datasets = do_manager.datasets.get_all()
    assert len(datasets) == 1

    # Retrieve dataset by name
    dataset_do = do_manager.datasets["my dataset"]
    assert isinstance(dataset_do, Dataset)
    assert len(dataset_do.private_files) > 0
    assert len(dataset_do.mock_files) > 0

    dataset_ds = ds_manager.wait_until_has_dataset(
        "my dataset",
        datasite=do_manager.email,
        timeout=DATASET_WAIT_TIMEOUT,
        poll_interval=DATASET_POLL_INTERVAL,
    )
    assert len(ds_manager.datasets.get_all()) == 1
    assert dataset_ds.mock_files[0].exists()

    mock_content_ds = (dataset_ds.mock_dir / "mock.txt").read_text()
    assert len(mock_content_ds) > 0

    def has_file(root_dir, filename):
        return any(p.name == filename for p in Path(root_dir).rglob("*"))

    assert has_file(ds_manager.syftbox_folder, "mock.txt")
    assert not has_file(ds_manager.syftbox_folder, "private.txt")


@pytest.mark.flaky(reruns=3, reruns_delay=2)
@pytest.mark.usefixtures("setup_delete_syftboxes")
def test_datasets_shared_with_any():
    """Test that datasets shared with 'any' become discoverable after peer approval."""
    # Create managers WITHOUT auto peer setup
    ds_manager, do_manager = create_rds_test_pair(
        do_email=EMAIL_DO,
        ds_email=EMAIL_DS,
        do_token_path=token_path_do,
        ds_token_path=token_path_ds,
        use_in_memory_cache=False,
        add_peers=False,  # Don't auto-add peers
    )

    mock_dset_path, private_dset_path, readme_path = create_tmp_dataset_files()

    # DO creates dataset with users='any' BEFORE peer is approved
    do_manager.create_dataset(
        name="any dataset",
        mock_path=mock_dset_path,
        private_path=private_dset_path,
        summary="Dataset shared with anyone",
        readme_path=readme_path,
        tags=["any"],
        users="any",
    )

    # DS should NOT see the dataset yet (not approved)
    ds_collections = ds_manager.sync_engine._connection_router.watcher_list_collections(
        DATASET_COLLECTION_PREFIX
    )
    assert not any(c["tag"] == "any dataset" for c in ds_collections)

    # DS adds peer, DO approves (this should share 'any' datasets)
    ds_manager.add_peer(do_manager.email)
    do_manager.load_peers()
    do_manager.approve_peer_request(ds_manager.email, peer_must_exist=False)

    # DS should now get the dataset
    ds_manager.wait_until_has_dataset(
        "any dataset",
        datasite=do_manager.email,
        timeout=DATASET_WAIT_TIMEOUT,
        poll_interval=DATASET_POLL_INTERVAL,
    )


@pytest.mark.flaky(reruns=3, reruns_delay=2)
@pytest.mark.usefixtures("setup_delete_syftboxes")
def test_jobs():
    ds_manager, do_manager = create_rds_test_pair(
        do_email=EMAIL_DO,
        ds_email=EMAIL_DS,
        do_token_path=token_path_do,
        ds_token_path=token_path_ds,
        use_in_memory_cache=False,
    )

    test_py_path = "/tmp/test.py"
    with open(test_py_path, "w") as f:
        f.write("""
print("hello from the job")
with open("outputs/result.json", "w") as f:
    f.write('{"result": 1}')
""")

    stdout_for_ds = {"stdout.txt": [ds_manager.email]}
    ds_manager.submit_python_job(
        user=do_manager.email,
        code_path=test_py_path,
        job_name="test.job",
        share_files=stdout_for_ds,
    )

    do_manager.sync()
    assert len(do_manager.job_client.jobs) == 1
    job = do_manager.job_client.jobs[0]
    assert job.requested_read_permissions == stdout_for_ds

    job.approve(share_files=stdout_for_ds)

    do_manager.job_runner.process_approved_jobs()

    # Before sharing: DS sees the approved stdout, not the outputs
    do_manager.sync()
    ds_manager.sync()
    ds_job = ds_manager.job_client.jobs[-1]
    assert len(ds_job.output_paths) == 0
    assert ds_job.approved_read_permissions == stdout_for_ds
    stdout = Path(ds_job.job_review_path) / "stdout.txt"
    assert "hello from the job" in stdout.read_text()

    # Share outputs with DS
    do_manager.share_job_results(job, share_outputs_with_submitter=True)

    do_manager.sync()
    ds_manager.sync()

    output_path = ds_manager.job_client.jobs[-1].output_paths[0]
    with open(output_path, "r") as f:
        json_content = json.loads(f.read())

    assert json_content["result"] == 1


RATE_LIMIT_POLICY = """import json, os
from pathlib import Path
path = Path(os.environ["SYFT_POLICY_DEFAULT_STATE_PATH"])
state = json.loads(path.read_text())
if state.get("calls", 0) >= 1:
    raise ValueError("Rate limit reached: 1 call")
state["calls"] = state.get("calls", 0) + 1
path.write_text(json.dumps(state))
"""


@pytest.mark.flaky(reruns=3, reruns_delay=2)
@pytest.mark.usefixtures("setup_delete_syftboxes")
def test_api_policies(tmp_path, monkeypatch):
    """Create an api with an input policy, call it, and hit the rate limit."""
    monkeypatch.setattr("syft_bg.approve.api_store.get_syftbg_dir", lambda: tmp_path)
    ds_manager, do_manager = create_rds_test_pair(
        do_email=EMAIL_DO,
        ds_email=EMAIL_DS,
        do_token_path=token_path_do,
        ds_token_path=token_path_ds,
        use_in_memory_cache=False,
    )
    project = tmp_path / "adder"
    project.mkdir()
    (project / "main.py").write_text(
        "import json\n"
        "a = json.load(open('params.json'))['a']\n"
        "json.dump({'double': 2 * a}, open('outputs/result.json', 'w'))\n"
    )
    (project / "params.json").write_text('{"a": 1}')
    ds_manager.submit_python_job(
        user=do_manager.email, code_path=str(project), job_name="adder"
    )
    do_manager.sync()
    policy = tmp_path / "rate_limit.py"
    policy.write_text(RATE_LIMIT_POLICY)
    assert create_api_from_job(do_manager.jobs[-1], input_policy=policy).success
    handler = ApprovedJobHandler(
        client=do_manager, config_path=tmp_path / "config.yaml", verbose=False
    )

    # Calls are requests. The first passes, the second is blocked; the job the
    # api was built from is a whole job, so it stays pending.
    do_manager.sync()
    ds_manager.sync()
    first = ds_manager.api.adder(2, block=False)
    second = ds_manager.api.adder(3, block=False)
    do_manager.sync()
    handler.run_approved_jobs()
    do_manager.sync()
    ds_manager.sync()

    jobs = {j.name: j for j in ds_manager.jobs}
    assert sorted([jobs[first.name].status, jobs[second.name].status]) == [
        "done",
        "failed",
    ]
    blocked = next(j for j in jobs.values() if j.status == "failed")
    assert blocked.policy_error == "ValueError: Rate limit reached: 1 call"


@pytest.mark.flaky(reruns=3, reruns_delay=2)
@pytest.mark.usefixtures("setup_delete_syftboxes")
def test_file_deletion_do_to_ds():
    """Test that DO can delete a file and it syncs to DS"""
    ds_manager, do_manager = create_test_pair(
        do_email=EMAIL_DO,
        ds_email=EMAIL_DS,
        do_token_path=token_path_do,
        ds_token_path=token_path_ds,
        use_in_memory_cache=False,
    )

    ctx = do_manager.datasite_owner_syncer.perm_context
    ctx.open(".").grant_read_access(ds_manager.email)

    datasite_dir_do = do_manager.syftbox_folder
    syftbox_dir_ds = ds_manager.syftbox_folder

    # DO creates a file
    result_rel_path = "test_file.txt"
    result_path = datasite_dir_do / do_manager.email / result_rel_path
    result_path.parent.mkdir(parents=True, exist_ok=True)
    with open(result_path, "w") as f:
        f.write("This is a test file")

    # DO syncs (sends file to DS)
    do_manager.sync()

    # DS syncs (receives file from DO)
    ds_manager.sync()

    # Verify file exists on DS side
    ds_file_path = syftbox_dir_ds / do_manager.email / result_rel_path
    assert ds_file_path.exists(), "File should exist on DS side after sync"

    # DO deletes the file
    result_path.unlink()
    assert not result_path.exists(), "File should be deleted on DO side"

    # DO syncs (propagates deletion)
    do_manager.sync()

    # DS syncs (receives deletion)
    ds_manager.sync()

    # Verify file is deleted on DS side
    assert not ds_file_path.exists(), (
        "File should be deleted on DS side after DO deletes and both sync"
    )

    # Verify hash is removed from caches
    do_cache = do_manager.datasite_owner_syncer.event_cache
    assert result_rel_path not in do_cache.file_hashes, (
        "Hash should be removed from DO cache"
    )

    ds_cache = ds_manager.datasite_watcher_syncer.datasite_watcher_cache
    expected_path = Path(do_manager.email) / result_rel_path
    assert expected_path not in ds_cache.file_hashes, (
        "Hash should be removed from DS cache"
    )


@pytest.mark.skipif(is_mock_mode(), reason="State persistence requires real GDrive")
@pytest.mark.flaky(reruns=3, reruns_delay=2)
@pytest.mark.usefixtures("setup_delete_syftboxes")
def test_google_drive_connection_load_state():
    # create the state

    # load the clients and add the peers
    manager_ds1, manager_do1 = create_rds_test_pair(
        do_email=EMAIL_DO,
        ds_email=EMAIL_DS,
        do_token_path=token_path_do,
        ds_token_path=token_path_ds,
        add_peers=True,
        load_peers=False,
    )

    grant_job_inbox_access(manager_do1.sync_engine, EMAIL_DS)

    # make some changes
    manager_ds1.sync_engine._send_file_change(
        path_for_job(EMAIL_DO, EMAIL_DS, "my.job"), "Hello, world!"
    )
    manager_ds1.sync_engine._send_file_change(
        path_for_job(EMAIL_DO, EMAIL_DS, "my_second.job"), "Hello, world!"
    )

    # create a dataset with "any" permission to test loading and cache
    mock_dset_path, private_dset_path, readme_path = create_tmp_dataset_files()
    manager_do1.create_dataset(
        name="load_state_dataset",
        mock_path=mock_dset_path,
        private_path=private_dset_path,
        summary="Dataset for load state test",
        readme_path=readme_path,
        tags=["test"],
        users="any",
    )

    # verify dataset was created and cache was populated
    assert len(manager_do1.datasets.get_all()) == 1
    assert (
        len(manager_do1.sync_engine.datasite_owner_syncer.any_shared_collections) == 1
    )

    # test loading the peers and loading the inbox
    manager_ds2, manager_do2 = create_rds_test_pair(
        do_email=EMAIL_DO,
        ds_email=EMAIL_DS,
        do_token_path=token_path_do,
        ds_token_path=token_path_ds,
        add_peers=False,
        load_peers=False,
    )

    # A real account can also hold requests from other accounts.
    manager_do2.load_peers()
    assert EMAIL_DS in [p.email for p in manager_do2.peers]

    manager_ds2.load_peers()
    assert EMAIL_DO in [p.email for p in manager_ds2.peers]

    # sync so we have something in the syftbox and do outbox
    manager_do2.sync()

    assert (
        len(
            manager_do2.sync_engine.datasite_owner_syncer.event_cache.get_cached_events()
        )
        == 2
    )

    # we have created some state now, so now we can log in again and load the state
    # use a fresh syftbox folder to simulate clean filesystem
    manager_ds3, manager_do3 = create_rds_test_pair(
        do_email=EMAIL_DO,
        ds_email=EMAIL_DS,
        do_token_path=token_path_do,
        ds_token_path=token_path_ds,
        add_peers=False,
        load_peers=True,
    )
    # A new login finds the DO's peer info with Drive's search, which can take
    # 1-2 minutes to show a file that another account shared.
    manager_ds3.wait_until_peered(EMAIL_DO, poll_interval=TEST_PAIR_POLL_INTERVAL)

    manager_do3.sync()
    manager_ds3.sync()

    loaded_events_do = (
        manager_do3.sync_engine.datasite_owner_syncer.event_cache.get_cached_events()
    )
    assert len(loaded_events_do) == 2

    watcher_cache_ds = (
        manager_ds3.sync_engine.datasite_watcher_syncer.datasite_watcher_cache
    )
    assert len(watcher_cache_ds.rolling_state_per_peer[manager_do3.email].events) == 2

    # verify datasets were loaded from GDrive
    loaded_datasets = manager_do3.datasets.get_all()
    assert len(loaded_datasets) == 1
    assert loaded_datasets[0].name == "load_state_dataset"

    # verify any_shared_collections cache was populated during pull_initial_state
    assert (
        len(manager_do3.sync_engine.datasite_owner_syncer.any_shared_collections) == 1
    )
    assert (
        manager_do3.sync_engine.datasite_owner_syncer.any_shared_collections[0][1]
        == "load_state_dataset"
    )


@pytest.mark.flaky(reruns=3, reruns_delay=2)
@pytest.mark.usefixtures("setup_delete_syftboxes")
def test_version_upgrade_breaks_communication():
    """
    Integration test for version negotiation:
    1. Initialize peers with matching versions and verify they are compatible
    2. Update one peer's version file (simulating an upgrade)
    3. Reload the version and verify peers are now incompatible
    """
    from syft.sync.version.version_info import VersionInfo

    # Phase 1: Create managers with compatible versions
    ds_manager, do_manager = create_test_pair(
        do_email=EMAIL_DO,
        ds_email=EMAIL_DS,
        do_token_path=token_path_do,
        ds_token_path=token_path_ds,
        use_in_memory_cache=False,
        check_versions=True,
    )

    # Wait for GDrive permissions to propagate
    sleep(2)

    # Verify initial version compatibility
    ds_manager.peer_manager.load_peer_info(do_manager.email)
    do_manager.peer_manager.load_peer_info(ds_manager.email)

    assert ds_manager.peer_manager.is_peer_version_compatible(do_manager.email), (
        "DS should see DO as compatible initially"
    )
    assert do_manager.peer_manager.is_peer_version_compatible(ds_manager.email), (
        "DO should see DS as compatible initially"
    )

    # Phase 2: Simulate DS "upgrading" to a new incompatible version
    ds_peering = ds_manager._connection_router.connections.peering_con

    current = VersionInfo.current()
    new_version = VersionInfo(
        syft_client_version="99.0.0",  # Incompatible version
        min_supported_syft_client_version="99.0.0",
        protocol_version=current.protocol_version,
        min_supported_protocol_version=current.min_supported_protocol_version,
        updated_at=current.updated_at,
    )

    # Write the new version to GDrive (simulating DS upgrading their client)
    own_info = ds_manager.peer_manager.get_own_peer_info()
    ds_peering.publish_peer_info(
        own_info.model_copy(update={"version_info": new_version})
    )

    # Phase 3: Clear DO's cached version of DS and reload from GDrive
    do_manager.peer_manager.clear_peer_info(ds_manager.email)

    # Reload DS's version (this fetches from GDrive)
    reloaded_info = do_manager.peer_manager.load_peer_info(ds_manager.email)

    # Verify the new version was loaded
    assert reloaded_info is not None, "Should be able to reload peer version"
    assert reloaded_info.version_info.syft_client_version == "99.0.0", (
        "Reloaded version should be the upgraded version"
    )

    # Verify versions are now incompatible
    assert not do_manager.peer_manager.is_peer_version_compatible(ds_manager.email), (
        "DO should now see DS as incompatible after version upgrade"
    )

    # Cleanup: Restore DS's version file to the original version
    ds_peering.publish_peer_info(own_info)


@pytest.mark.skipif(is_mock_mode(), reason="A second login needs the same Drive")
@pytest.mark.flaky(reruns=3, reruns_delay=2)
@pytest.mark.usefixtures("setup_delete_syftboxes")
def test_ds_removes_do_that_deleted_syftbox():
    ds_manager, do_manager = create_test_pair(
        do_email=EMAIL_DO,
        ds_email=EMAIL_DS,
        do_token_path=token_path_do,
        ds_token_path=token_path_ds,
        add_peers=True,
        load_peers=True,
    )
    grant_job_inbox_access(do_manager, EMAIL_DS)
    job_path = path_for_job(EMAIL_DO, EMAIL_DS)
    ds_manager._send_file_change(job_path, "print('hi')")
    ds_files = ds_manager.datasite_watcher_syncer.datasite_watcher_cache.file_connection

    def job_received():
        do_manager.sync()
        ds_manager.sync()
        return True if job_path in ds_files.get_keys() else None

    _poll(job_received, "the DS to receive the job file")

    # The DO deletes its SyftBox: the DS removes it, with the job file.
    do_manager.delete_syftbox(verbose=False, broadcast_delete_events=False)

    def do_removed():
        ds_manager.load_peers()
        return (
            True if ds_manager.peer_manager.get_cached_peer(EMAIL_DO) is None else None
        )

    _poll(do_removed, "the DS to remove the DO whose SyftBox is gone")
    assert job_path not in ds_files.get_keys()

    # The DO logs in with a new SyftBox, the DS adds it again, and it approves.
    _, new_do_manager = create_test_pair(
        do_email=EMAIL_DO,
        ds_email=EMAIL_DS,
        do_token_path=token_path_do,
        ds_token_path=token_path_ds,
        add_peers=False,
    )
    ds_manager.add_peer(EMAIL_DO, sync=False)

    def new_do_approves():
        new_do_manager.load_peers()
        if not new_do_manager.peer_manager.requested_by_peer_peers:
            return None
        new_do_manager.approve_peer_request(EMAIL_DS, verbose=False)
        return True

    _poll(new_do_approves, "the new DO to see the request of the DS")

    def ds_connected_again():
        ds_manager.load_peers()
        return True if ds_manager.peer_manager.approved_peers else None

    _poll(ds_connected_again, "the DS to see the approval of the new DO")

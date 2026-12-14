"""Datasets through Drive's changes feed, while Drive's search does not show the
folders another account shared yet, as on a Workspace account."""

from dataset_test_utils import create_tmp_dataset_files

from syft.sync.connections.drive.drive_connections import drive_cached_client_of
from syft_rds import SyftRDSClient

DATASET_NAME = "my dataset"


def _pair_while_search_hides_shared_files():
    """(ds, do), whose Drive search leaves out the folders another account owns."""
    ds, do = SyftRDSClient.pair_with_mock_drive_service_connection(
        use_in_memory_cache=False
    )
    cached_client = drive_cached_client_of(
        ds.sync_engine._connection_router.connections
    )
    cached_client.client.drive_service._backing_store.search_hides_shared_files = True
    return ds, do


def _create_dataset_shared_with(do: SyftRDSClient, ds_email: str) -> None:
    mock_path, private_path, readme_path = create_tmp_dataset_files()
    do.create_dataset(
        name=DATASET_NAME,
        mock_path=mock_path,
        private_path=private_path,
        summary="A dataset",
        readme_path=readme_path,
        users=[ds_email],
    )


def test_ds_gets_dataset_while_search_hides_shared_files():
    ds, do = _pair_while_search_hides_shared_files()
    _create_dataset_shared_with(do, ds.email)

    ds.sync()

    [dataset] = ds.datasets.get_all()
    assert dataset.name == DATASET_NAME
    assert len(dataset.mock_files) > 0


def test_ds_drops_deleted_dataset_while_search_hides_shared_files():
    ds, do = _pair_while_search_hides_shared_files()
    _create_dataset_shared_with(do, ds.email)
    ds.sync()
    assert len(ds.datasets.get_all()) == 1
    do.delete_dataset(DATASET_NAME, require_confirmation=False)

    ds.sync()

    assert ds.datasets.get_all() == []

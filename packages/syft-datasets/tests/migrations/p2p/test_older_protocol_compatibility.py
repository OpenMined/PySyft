"""Reading/writing datasets against every released syft-dataset on-disk layout.

Each fixture tree under fixtures/ is named
``syft_dataset-<version>-protocol<p>_syftbox`` and holds a SyftBox exactly as
that release wrote a dataset to disk (a ``demo`` dataset: mock files + readme +
dataset.yaml, plus a private_metadata.yaml). The current code must still read,
upgrade and byte-exactly round-trip all of them. Fixtures are written after each
release by `just post-release` (scripts/post_release.py).
"""

import re
import shutil
from pathlib import Path

import pytest
from syft_datasets.config import SyftBoxConfig
from syft_datasets.dataset_manager import SyftDatasetManager
from syft_datasets.dataset_storage import DatasetStorage
from syft_datasets.migrations import dataset_registry

DO_EMAIL = "do@test.org"
DATASET = "demo"

FIXTURES_DIR = Path(__file__).parent / "fixtures"
RELEASE_FIXTURES = sorted(FIXTURES_DIR.glob("syft_dataset-*-protocol*_syftbox"))

released_syftbox_fixtures = pytest.mark.parametrize(
    "released_syftbox_path", RELEASE_FIXTURES, ids=lambda f: f.name
)


def _protocol_of(fixture: Path) -> str:
    return re.search(r"-protocol(\d+)_syftbox$", fixture.name).group(1)


def _syftbox_w_old_datasets(fixture: Path, tmp_path: Path) -> Path:
    syftbox = tmp_path / "SyftBox"
    shutil.copytree(fixture, syftbox)
    return syftbox


def _dataset_manager(syftbox: Path) -> SyftDatasetManager:
    return SyftDatasetManager(syftbox_folder_path=syftbox, email=DO_EMAIL)


def _dataset_storage(syftbox: Path) -> DatasetStorage:
    return DatasetStorage(config=SyftBoxConfig(syftbox_folder=syftbox, email=DO_EMAIL))


@released_syftbox_fixtures
def test_old_datasets_load_and_upgrade(released_syftbox_path: Path, tmp_path: Path):
    syftbox = _syftbox_w_old_datasets(released_syftbox_path, tmp_path)
    mgr = _dataset_manager(syftbox)

    datasets = mgr.get_all()
    assert {d.name for d in datasets} == {DATASET}
    dataset = datasets[0]
    # Loads into the latest registered version in memory.
    assert dataset.version == dataset_registry.latest_version("Dataset")
    assert dataset.owner == DO_EMAIL
    assert dataset._ref.protocol_version == _protocol_of(released_syftbox_path)
    # Private config also loads/upgrades to latest.
    ref = mgr.storage.find_dataset_ref(DO_EMAIL, DATASET)
    private_config = mgr.storage.read_private_config(ref)
    assert private_config.version == dataset_registry.latest_version(
        "PrivateDatasetConfig"
    )


@released_syftbox_fixtures
def test_write_back_is_byte_exact(released_syftbox_path: Path, tmp_path: Path):
    syftbox = _syftbox_w_old_datasets(released_syftbox_path, tmp_path)
    storage = _dataset_storage(syftbox)

    ref = storage.find_dataset_ref(DO_EMAIL, DATASET)
    metadata_path = storage.metadata_path(ref)
    original_bytes = metadata_path.read_text()

    # Read (upgrade in memory) then write back in that release's layout/format.
    dataset = storage.read_dataset(ref)
    storage.write_dataset_metadata(ref, dataset)

    assert metadata_path.read_text() == original_bytes
    assert "canonical_name" in metadata_path.read_text()


@released_syftbox_fixtures
def test_mixed_protocol_listing(released_syftbox_path: Path, tmp_path: Path):
    syftbox = _syftbox_w_old_datasets(released_syftbox_path, tmp_path)
    mgr = _dataset_manager(syftbox)

    # A newly created dataset (default protocol) coexists with the old one.
    src = tmp_path / "src"
    src.mkdir()
    mock = src / "mock.csv"
    mock.write_text("id\n1\n")
    private = src / "private.csv"
    private.write_text("id\n1\n")
    mgr.create(name="fresh", mock_path=mock, private_path=private)

    assert {d.name for d in mgr.get_all()} == {DATASET, "fresh"}


@released_syftbox_fixtures
def test_dataset_reprs_do_not_error(released_syftbox_path: Path, tmp_path: Path):
    syftbox = _syftbox_w_old_datasets(released_syftbox_path, tmp_path)
    datasets = _dataset_manager(syftbox).get_all()

    for render in (repr, str, lambda o: o._repr_html_()):
        assert render(datasets)
        assert render(datasets[0])

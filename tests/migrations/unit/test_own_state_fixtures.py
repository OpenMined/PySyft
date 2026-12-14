"""Every version of own state that a release saved still loads.

fixtures/<canonical_name>/v<version>.json is a file as a release saved it;
`just post-release` writes one for each new version. The version 1 files of
Checkpoint, IncrementalCheckpoint and RollingState were written by v0.10.2,
before these objects were versioned. Once a release has saved a version, its
class must not change, or the files users saved no longer load. A version that no
release saved yet has no file, and may still change.
"""

import json
from pathlib import Path

import pytest
import syft  # noqa: F401 -- imports the checkpoint and rolling state classes
from syft.migrations import load_own_state, own_state_registry

FIXTURES_DIR = Path(__file__).parent / "fixtures"
# A file saved before versioning has no canonical_name, and an int version.
HEADER_FIELDS = {"canonical_name", "version"}
SAVED_FILES = sorted(FIXTURES_DIR.glob("*/v*.json"))
saved_files = pytest.mark.parametrize(
    "saved_file", SAVED_FILES, ids=lambda path: f"{path.parent.name}-{path.stem}"
)


def _saved_version(saved_file: Path) -> tuple[str, str]:
    """The canonical name and the version of an example file, from its path."""
    return saved_file.parent.name, saved_file.stem.removeprefix("v")


@saved_files
def test_saved_file_reads_back_unchanged(saved_file: Path):
    # Any change to the class of a saved version changes what it reads back,
    # also a field added with a default.
    canonical_name, version = _saved_version(saved_file)
    saved_fields = json.loads(saved_file.read_bytes())
    body_fields = {
        name: value for name, value in saved_fields.items() if name not in HEADER_FIELDS
    }
    saved_class = own_state_registry.get_class(canonical_name, version)
    saved_state = saved_class.model_validate_json(json.dumps(body_fields))
    read_back_fields = json.loads(saved_state.model_dump_json(exclude=HEADER_FIELDS))
    assert read_back_fields == body_fields


@saved_files
def test_saved_file_upgrades_to_latest(saved_file: Path):
    canonical_name, _ = _saved_version(saved_file)
    loaded_state = load_own_state(saved_file.read_bytes(), canonical_name)
    assert loaded_state.version == own_state_registry.latest_version(canonical_name)

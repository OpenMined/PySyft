"""Every saved version of own state still loads, from an example file per version.

fixtures/<canonical_name>/v<version>.json is a file as a client saved it. The
version 1 files were written by v0.10.2, before these objects were versioned.
Once a release has saved a version, its class must not change, or the files
users saved no longer load.
"""

import json
from pathlib import Path

import pytest
import syft  # noqa: F401 -- imports the checkpoint and rolling state classes
from syft.migrations import load_own_state, own_state_registry

FIXTURES_DIR = Path(__file__).parent / "fixtures"
# A file saved before versioning has no canonical_name, and an int version.
HEADER_FIELDS = {"canonical_name", "version"}
SAVED_VERSIONS = [
    (canonical_name, version)
    for canonical_name in own_state_registry.objects
    for version in own_state_registry.versions(canonical_name)
]


def _read_fixture(canonical_name: str, version: str) -> bytes:
    path = FIXTURES_DIR / canonical_name / f"v{version}.json"
    assert path.exists(), f"Missing {path}; add one for every registered version."
    return path.read_bytes()


@pytest.mark.parametrize(("canonical_name", "version"), SAVED_VERSIONS)
def test_saved_file_reads_back_unchanged(canonical_name: str, version: str):
    # Any change to the class of a saved version changes what it reads back,
    # also a field added with a default.
    saved_fields = json.loads(_read_fixture(canonical_name, version))
    body_fields = {
        name: value for name, value in saved_fields.items() if name not in HEADER_FIELDS
    }
    saved_class = own_state_registry.get_class(canonical_name, version)
    saved_state = saved_class.model_validate_json(json.dumps(body_fields))
    read_back_fields = json.loads(saved_state.model_dump_json(exclude=HEADER_FIELDS))
    assert read_back_fields == body_fields


@pytest.mark.parametrize(("canonical_name", "version"), SAVED_VERSIONS)
def test_saved_file_upgrades_to_latest(canonical_name: str, version: str):
    loaded_state = load_own_state(
        _read_fixture(canonical_name, version), canonical_name
    )
    assert loaded_state.version == own_state_registry.latest_version(canonical_name)

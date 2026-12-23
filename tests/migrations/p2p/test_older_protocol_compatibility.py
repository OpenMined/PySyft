"""Reading every released syft serialized format with the current code.

Each fixture directory under fixtures/ is named ``syft-<version>-protocol<p>``
and holds the serialized artifacts exactly as that release produced them: the
published SYFT_version.json, one msgv2 proposed-changes blob and one events blob.
The current code must still read, upgrade and round-trip all of them. Fixtures
are written after each release by `just post-release` (scripts/post_release.py).
"""

import io
import json
import re
import tarfile
from pathlib import Path

import pytest

from syft.migrations import client_registry
from syft.sync.events.file_change_event import (
    MESSAGE_JSON_NAME,
    FileChangeEventsMessage,
)
from syft.sync.messages.proposed_filechange import ProposedFileChangesMessage
from syft.sync.utils.syftbox_utils import COMPRESSED_DATA_MEMBER_NAME, uncompress_data
from syft.sync.version.peer_info import PeerInfo
from tests.unit.utils import memory_checkpoint_state_folder

FIXTURES_DIR = Path(__file__).parent / "fixtures"
RELEASE_FIXTURES = sorted(FIXTURES_DIR.glob("*-protocol*"))

released_fixtures = pytest.mark.parametrize(
    "fixture", RELEASE_FIXTURES, ids=lambda f: f.name
)


def _protocol_of(fixture: Path) -> str:
    return re.search(r"-protocol(\d+)$", fixture.name).group(1)


def _events_message_json(blob: bytes) -> dict:
    """The JSON of the events message ``blob``, as either syft protocol sends it."""
    with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as tar:
        has_message_json = MESSAGE_JSON_NAME in tar.getnames()
        json_name = (
            MESSAGE_JSON_NAME if has_message_json else COMPRESSED_DATA_MEMBER_NAME
        )
        return json.loads(tar.extractfile(json_name).read())


def _single(fixture: Path, pattern: str) -> Path:
    matches = list(fixture.glob(pattern))
    assert len(matches) == 1, f"expected one {pattern} in {fixture.name}"
    return matches[0]


@released_fixtures
def test_version_file_reads_and_round_trips(fixture: Path):
    raw = _single(fixture, "SYFT_version.json").read_text()
    assert "canonical_name" in json.loads(raw)

    # Read as a client reads a peer's file.
    info = PeerInfo.from_json(raw)
    assert info.version == client_registry.latest_version("PeerInfo")
    assert info.version_info.version == client_registry.latest_version("VersionInfo")
    assert info.version_info.syft_client_version
    # Round-trip: what the current code writes must load again.
    assert PeerInfo.from_json(info.to_json()) == info


@released_fixtures
def test_proposed_message_reads_and_round_trips(fixture: Path):
    blob = _single(fixture, "msgv2_*.tar.gz").read_bytes()
    assert "canonical_name" in json.loads(uncompress_data(blob))

    message = ProposedFileChangesMessage.from_compressed_data(blob)
    assert message.version == client_registry.latest_version(
        "ProposedFileChangesMessage"
    )
    changes = {c.path_in_datasite.name: c for c in message.proposed_file_changes}
    assert changes["notes.txt"].content == "hello from the release fixture"
    assert changes["blob.bin"].content == b"\x00\x01\x02fixture-binary"
    deletion = changes["removed.txt"]
    assert deletion.is_deleted and deletion.content is None
    assert deletion.new_hash is None and deletion.content_type is None

    # Upgrade-on-write: what the current code re-emits carries identity fields.
    rewritten = message.as_compressed_data()
    assert b'"canonical_name"' in uncompress_data(rewritten)
    restored = ProposedFileChangesMessage.from_compressed_data(rewritten)
    assert restored.proposed_file_changes == message.proposed_file_changes


@released_fixtures
def test_events_message_reads_and_round_trips(fixture: Path):
    blob = _single(fixture, "syfteventsmessagev3_*.tar.gz").read_bytes()
    assert "canonical_name" in _events_message_json(blob)

    message = FileChangeEventsMessage.from_compressed_data(blob)
    assert message.version == client_registry.latest_version("FileChangeEventsMessage")
    events = {e.path_in_datasite.name: e for e in message.events}
    assert events["notes.txt"].content == "hello from the release fixture"
    assert events["blob.bin"].content == b"\x00\x01\x02fixture-binary"
    assert events["removed.txt"].is_deleted and events["removed.txt"].content is None

    # Upgrade-on-write: what the current code re-emits, as either protocol
    # sends it, carries identity fields.
    for rewritten in (message.as_compressed_data(), message.as_content_archive()):
        assert "canonical_name" in _events_message_json(rewritten)
        restored = FileChangeEventsMessage.from_compressed_data(rewritten)
        assert restored.events == message.events


@released_fixtures
def test_events_message_stores_content_in_folder(fixture: Path):
    blob = _single(fixture, "syfteventsmessagev3_*.tar.gz").read_bytes()
    checkpoint_state_folder = memory_checkpoint_state_folder("do@test.org")

    stored = FileChangeEventsMessage.extract_events(
        io.BytesIO(blob), checkpoint_state_folder
    )

    events = {e.path_in_datasite.name: e for e in stored}
    assert events["notes.txt"].content == "hello from the release fixture"
    assert events["blob.bin"].content == b"\x00\x01\x02fixture-binary"
    assert events["removed.txt"].is_deleted


@released_fixtures
def test_fixture_protocol_is_in_registry_history(fixture: Path):
    """Every fixture's protocol is either the current one or a released one
    the registry knows the schema for (so downgrades can target it)."""
    protocol = _protocol_of(fixture)
    schema = client_registry.schema_for_protocol_version(protocol)
    assert {
        "VersionInfo",
        "ProposedFileChangesMessage",
        "FileChangeEventsMessage",
    } <= set(schema.supported_versions)

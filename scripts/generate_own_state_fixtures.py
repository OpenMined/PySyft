"""Write an example file of the latest version of each kind of own state.

Run by `just post-release` on the release tag, so each file is exactly what that
release saves. An existing file is never rewritten: once a release saved a
version, that version is frozen, and test_own_state_fixtures.py checks its class
against the file.

Writes tests/migrations/unit/fixtures/<canonical_name>/v<version>.json.
"""

import hashlib
import json
import sys
from collections.abc import Callable
from pathlib import Path
from uuid import UUID

from syft_migration import MigratableObject

from syft.migrations import own_state_registry
from syft.sync.checkpoints.checkpoint import (
    CHECKPOINT_CANONICAL_NAME,
    INCREMENTAL_CHECKPOINT_CANONICAL_NAME,
    STORED_CHECKPOINT_CANONICAL_NAME,
    Checkpoint,
    CheckpointFile,
    IncrementalCheckpoint,
    StoredCheckpoint,
    StoredCheckpointFile,
)
from syft.sync.checkpoints.rolling_state import (
    ROLLING_STATE_CANONICAL_NAME,
    STORED_ROLLING_STATE_CANONICAL_NAME,
    RollingState,
    StoredRollingState,
)
from syft.sync.events.file_change_event import (
    FileChangeEvent,
    FileChangeEventsMessageFileName,
    StoredFileChangeEvent,
)
from syft.sync.peers.peer import PeerState
from syft.sync.peers.peer_registry import (
    PEER_REGISTRY_CANONICAL_NAME,
    PeerRegistry,
    PeerRegistryEntry,
)

FIXTURES_DIR = (
    Path(__file__).resolve().parents[1] / "tests" / "migrations" / "unit" / "fixtures"
)
EMAIL = "owner@example.org"
CSV_PATH = "public/syft_datasets/census/mock.csv"
CSV_TEXT = "age,income\n34,52000\n"
PNG_PATH = "public/syft_datasets/census/logo.png"
PNG_BYTES = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR"
DELETED_PATH = "public/old.txt"
SAVED_AT = 1796000000.0


def _sha256(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def _file_change_event(
    event_number: int, path: str, content: str | bytes | None
) -> FileChangeEvent:
    """A change of the file at path; None as content makes it a delete."""
    is_deleted = content is None
    raw_content = content.encode() if isinstance(content, str) else content
    return FileChangeEvent(
        id=UUID(int=event_number),
        path_in_datasite=Path(path),
        datasite_email=EMAIL,
        content=content,
        old_hash=None,
        new_hash=None if is_deleted else _sha256(raw_content),
        is_deleted=is_deleted,
        submitted_timestamp=SAVED_AT + event_number,
        timestamp=SAVED_AT + event_number + 0.5,
    )


def _stored_file_change_event(
    event_number: int, path: str, content: str | bytes | None
) -> StoredFileChangeEvent:
    """A change of the file at path as a DS stores it: its content is not in the JSON."""
    event = _file_change_event(event_number, path, content)
    return StoredFileChangeEvent.model_validate(event.model_dump(exclude={"content"}))


def _received_msg_id(timestamp: float) -> str:
    return FileChangeEventsMessageFileName(
        id=UUID(int=9), timestamp=timestamp
    ).as_string()


def _checkpoint() -> Checkpoint:
    return Checkpoint(
        timestamp=SAVED_AT,
        email=EMAIL,
        last_event_timestamp=SAVED_AT - 0.5,
        files=[
            CheckpointFile(
                path=CSV_PATH,
                hash=_sha256(CSV_TEXT.encode()),
                content=CSV_TEXT.encode(),
            ),
            CheckpointFile(path=PNG_PATH, hash=_sha256(PNG_BYTES), content=PNG_BYTES),
        ],
    )


def _incremental_checkpoint() -> IncrementalCheckpoint:
    return IncrementalCheckpoint(
        timestamp=SAVED_AT,
        email=EMAIL,
        sequence_number=1,
        events=[
            _file_change_event(1, CSV_PATH, CSV_TEXT),
            _file_change_event(2, PNG_PATH, None),
        ],
    )


def _stored_checkpoint() -> StoredCheckpoint:
    return StoredCheckpoint(
        timestamp=SAVED_AT + 300,
        email=EMAIL,
        last_event_timestamp=SAVED_AT + 2.5,
        files=[
            StoredCheckpointFile(
                path=CSV_PATH, hash=_sha256(CSV_TEXT.encode()), content_id=UUID(int=11)
            ),
            StoredCheckpointFile(
                path=PNG_PATH, hash=_sha256(PNG_BYTES), content_id=UUID(int=12)
            ),
        ],
    )


def _rolling_state() -> RollingState:
    return RollingState(
        timestamp=SAVED_AT + 10,
        email=EMAIL,
        base_checkpoint_timestamp=SAVED_AT,
        last_event_timestamp=SAVED_AT + 3.5,
        events=[_file_change_event(3, PNG_PATH, PNG_BYTES)],
        received_msg_ids=[_received_msg_id(SAVED_AT + 3)],
    )


def _stored_rolling_state() -> StoredRollingState:
    return StoredRollingState(
        timestamp=SAVED_AT + 400,
        email=EMAIL,
        base_checkpoint_timestamp=SAVED_AT + 300,
        last_event_timestamp=SAVED_AT + 6.5,
        events=[
            _stored_file_change_event(4, CSV_PATH, CSV_TEXT),
            _stored_file_change_event(5, PNG_PATH, PNG_BYTES),
            _stored_file_change_event(6, DELETED_PATH, None),
        ],
        received_msg_ids=[_received_msg_id(SAVED_AT + 100)],
    )


def _peer_registry() -> PeerRegistry:
    accepted_peer = PeerRegistryEntry(
        state=PeerState.ACCEPTED,
        public_encryption_bundle={"id": "did:syft:peer@example.org"},
        syftbox_id="3f2b6c1e9a4d4e7f8b0c5d2a1e6f9b3c",
    )
    requested_peer = PeerRegistryEntry(state=PeerState.REQUESTED_BY_ME)
    return PeerRegistry(
        peers={
            "peer@example.org": accepted_peer,
            "other@example.org": requested_peer,
        }
    )


EXAMPLE_BUILDERS: dict[str, Callable[[], MigratableObject]] = {
    CHECKPOINT_CANONICAL_NAME: _checkpoint,
    INCREMENTAL_CHECKPOINT_CANONICAL_NAME: _incremental_checkpoint,
    ROLLING_STATE_CANONICAL_NAME: _rolling_state,
    STORED_CHECKPOINT_CANONICAL_NAME: _stored_checkpoint,
    STORED_ROLLING_STATE_CANONICAL_NAME: _stored_rolling_state,
    PEER_REGISTRY_CANONICAL_NAME: _peer_registry,
}


def main() -> None:
    objects_without_builder = set(own_state_registry.objects) - set(EXAMPLE_BUILDERS)
    if objects_without_builder:
        sys.exit(
            f"No example for {', '.join(sorted(objects_without_builder))}; add one "
            "to EXAMPLE_BUILDERS in scripts/generate_own_state_fixtures.py."
        )
    for canonical_name, build_example in EXAMPLE_BUILDERS.items():
        example = build_example()
        path = FIXTURES_DIR / canonical_name / f"v{example.version}.json"
        if path.exists():
            print(f"Example already present: {path}")
            continue
        # Exactly the JSON the client saves, before any compression.
        saved_fields = json.loads(example.model_dump_json())
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(saved_fields, indent=2) + "\n")
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()

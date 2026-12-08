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
    Checkpoint,
    CheckpointFile,
    IncrementalCheckpoint,
)
from syft.sync.checkpoints.rolling_state import (
    ROLLING_STATE_CANONICAL_NAME,
    RollingState,
)
from syft.sync.events.file_change_event import (
    FileChangeEvent,
    FileChangeEventsMessageFileName,
)
from syft.sync.utils.syftbox_utils import uncompress_data

FIXTURES_DIR = (
    Path(__file__).resolve().parents[1] / "tests" / "migrations" / "unit" / "fixtures"
)
EMAIL = "owner@example.org"
CSV_PATH = "public/syft_datasets/census/mock.csv"
CSV_TEXT = "age,income\n34,52000\n"
PNG_PATH = "public/syft_datasets/census/logo.png"
PNG_BYTES = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR"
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


def _rolling_state() -> RollingState:
    received_msg_id = FileChangeEventsMessageFileName(
        id=UUID(int=9), timestamp=SAVED_AT + 3
    ).as_string()
    return RollingState(
        timestamp=SAVED_AT + 10,
        email=EMAIL,
        base_checkpoint_timestamp=SAVED_AT,
        last_event_timestamp=SAVED_AT + 3.5,
        events=[_file_change_event(3, PNG_PATH, PNG_BYTES)],
        received_msg_ids=[received_msg_id],
    )


EXAMPLE_BUILDERS: dict[str, Callable[[], MigratableObject]] = {
    CHECKPOINT_CANONICAL_NAME: _checkpoint,
    INCREMENTAL_CHECKPOINT_CANONICAL_NAME: _incremental_checkpoint,
    ROLLING_STATE_CANONICAL_NAME: _rolling_state,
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
        # Exactly what the client saves, without the compression.
        saved_fields = json.loads(uncompress_data(example.as_compressed_data()))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(saved_fields, indent=2) + "\n")
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()

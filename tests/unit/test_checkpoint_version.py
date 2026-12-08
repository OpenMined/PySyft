"""A checkpoint or rolling state from a later client is refused, not restored.

Both models carry a `version` field that nothing read. A later client can change
what a field means while the object still parses, because pydantic accepts a
document that holds every field it knows. The restore would then be wrong and
silent.

Refusing is cheap here. Every load site already falls back to a download of all
events when a checkpoint fails to load, so an unusable checkpoint costs one slow
cold start and nothing else.
"""

import base64
import json

import pytest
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
from syft.sync.utils.syftbox_utils import compress_data

EMAIL = "alice@example.com"


def _later_version(canonical_name: str) -> str:
    return str(int(own_state_registry.latest_version(canonical_name)) + 1)


def _checkpoint(**kwargs) -> Checkpoint:
    return Checkpoint(email=EMAIL, **kwargs)


def _incremental(**kwargs) -> IncrementalCheckpoint:
    return IncrementalCheckpoint(email=EMAIL, sequence_number=1, **kwargs)


def _rolling(**kwargs) -> RollingState:
    return RollingState(email=EMAIL, base_checkpoint_timestamp=1.0, **kwargs)


def test_a_checkpoint_round_trips():
    checkpoint = _checkpoint(
        files=[CheckpointFile(path="a.bin", hash="h", content=b"\x00\xff")]
    )
    loaded = Checkpoint.from_compressed_data(checkpoint.as_compressed_data())
    assert loaded == checkpoint


def test_an_incremental_checkpoint_round_trips():
    incremental = _incremental()
    loaded = IncrementalCheckpoint.from_compressed_data(
        incremental.as_compressed_data()
    )
    assert loaded == incremental


def test_a_rolling_state_round_trips():
    rolling_state = _rolling()
    loaded = RollingState.from_compressed_data(rolling_state.as_compressed_data())
    assert loaded == rolling_state


def test_a_later_checkpoint_is_refused():
    later_version = _later_version(CHECKPOINT_CANONICAL_NAME)
    data = _checkpoint(version=later_version).as_compressed_data()
    with pytest.raises(ValueError, match=f"version {later_version}"):
        Checkpoint.from_compressed_data(data)


def test_a_later_incremental_checkpoint_is_refused():
    later_version = _later_version(INCREMENTAL_CHECKPOINT_CANONICAL_NAME)
    data = _incremental(version=later_version).as_compressed_data()
    with pytest.raises(ValueError, match=f"version {later_version}"):
        IncrementalCheckpoint.from_compressed_data(data)


def test_a_later_rolling_state_is_refused():
    later_version = _later_version(ROLLING_STATE_CANONICAL_NAME)
    data = _rolling(version=later_version).as_compressed_data()
    with pytest.raises(ValueError, match=f"version {later_version}"):
        RollingState.from_compressed_data(data)


def test_a_version_1_checkpoint_loads_its_text_content():
    # Version 1 stored content as text. "true" is valid base64 too, so a base64
    # read would give other bytes without an error.
    version_1 = {
        "version": 1,
        "timestamp": 1.0,
        "email": EMAIL,
        "last_event_timestamp": 1.0,
        "files": [{"path": "public/a.txt", "hash": "abc", "content": "true"}],
    }
    data = compress_data(json.dumps(version_1).encode("utf-8"))

    loaded = Checkpoint.from_compressed_data(data)

    assert isinstance(loaded, Checkpoint)
    assert loaded.files[0].content == b"true"
    reloaded = Checkpoint.from_compressed_data(loaded.as_compressed_data())
    assert reloaded.files[0].content == b"true"


def test_checkpoint_saved_before_versioning_loads_base64_content():
    # Saved before checkpoints were versioned objects: an int version and no
    # canonical_name. The content must still decode from base64.
    version_2 = {
        "version": 2,
        "timestamp": 1.0,
        "email": EMAIL,
        "last_event_timestamp": 1.0,
        "files": [
            {
                "path": "a.bin",
                "hash": "h",
                "content": base64.b64encode(b"\x00\xff").decode(),
            }
        ],
    }
    data = compress_data(json.dumps(version_2).encode("utf-8"))

    loaded = Checkpoint.from_compressed_data(data)

    assert loaded.files[0].content == b"\x00\xff"


def test_rolling_state_saved_before_versioning_loads():
    # As v0.10.2 saved it: only a DO saved a rolling state, with no received ids.
    version_1 = {
        "version": 1,
        "timestamp": 1.0,
        "email": EMAIL,
        "base_checkpoint_timestamp": 2.0,
    }

    loaded = RollingState.from_json(json.dumps(version_1).encode("utf-8"))

    assert loaded.base_checkpoint_timestamp == 2.0
    assert loaded.received_msg_ids == []

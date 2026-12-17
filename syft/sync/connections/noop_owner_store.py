"""A DO store that keeps nothing.

A webrtc_only DO keeps no owner state: no checkpoints and no rolling state. It
restarts from its local caches: its datasite files, its file hashes and its
local event log. This store is for that mode, because a WebRTC user has no
Drive.
"""

from syft.sync.connections.protocols import OwnerStoreConnection


class NOOPOwnerStoreConnection(OwnerStoreConnection):
    """``OwnerStoreConnection`` that keeps nothing."""

    def append_event(self, name: str, data: bytes) -> str:
        """Do nothing, and return no handle."""
        return ""

    def list_event_handles(self, since_timestamp: float | None = None) -> list[str]:
        return []

    def fetch(self, handle: str) -> bytes:
        raise FileNotFoundError(f"This store keeps nothing, so not {handle!r}")

    def put_checkpoint(self, name: str, data: bytes) -> str:
        """Do nothing, and return no handle."""
        return ""

    def latest_checkpoint(self) -> bytes | None:
        return None

    def put_incremental(self, name: str, data: bytes) -> str:
        """Do nothing, and return no handle."""
        return ""

    def all_incrementals(self) -> list[bytes]:
        return []

    def incremental_count(self) -> int:
        return 0

    def next_incremental_sequence(self) -> int:
        return 0

    def delete_incrementals(self) -> None:
        """Do nothing: this store holds no incrementals."""

    def put_rolling_state(self, name: str, data: bytes) -> str:
        """Do nothing, and return no handle."""
        return ""

    def get_rolling_state(self) -> bytes | None:
        return None

    def delete_rolling_state(self) -> None:
        """Do nothing: this store holds no rolling state."""

    def delete_all(self) -> int:
        """Delete nothing: this store holds nothing. Return 0."""
        return 0

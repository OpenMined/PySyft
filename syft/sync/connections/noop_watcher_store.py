"""A DS store that keeps nothing.

The watcher cache already keeps a local copy of the state from each DO, in
``<syftbox>/.cache/watcher_checkpoint_state/``. With this store, the DS
restores from that local copy. WebRTC mode uses it, because a WebRTC user has
no Drive.
"""

from typing import BinaryIO

from syft.sync.connections.protocols import WatcherStoreConnection


class NoopWatcherStoreConnection(WatcherStoreConnection):
    """``WatcherStoreConnection`` that keeps nothing besides the local copy."""

    def put_checkpoint(self, peer: str, source: BinaryIO) -> None:
        """Do nothing: the local copy holds the checkpoint."""

    def get_checkpoint(self, peer: str, target: BinaryIO) -> bool:
        return False

    def put_rolling_state(self, peer: str, source: BinaryIO) -> None:
        """Do nothing: the local copy holds the rolling state."""

    def get_rolling_state(self, peer: str, target: BinaryIO) -> bool:
        return False

    def reset(self, peer: str) -> None:
        """Do nothing: this store holds nothing for ``peer``."""

    def peers_with_saved_state(self) -> list[str]:
        return []

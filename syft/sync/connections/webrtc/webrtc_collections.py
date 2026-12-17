"""Collections, such as datasets, in WebRTC mode. They do not go over WebRTC
yet, so a WebRTC client registers no collection specs, and each call here
raises."""

from syft.sync.connections.base_connection import FileCollection
from syft.sync.connections.protocols import CollectionsConnection

DATASETS_NOT_BUILT_MESSAGE = (
    "Datasets do not go over WebRTC yet. To share datasets, log in with "
    "drive_only=True or webrtc_with_drive=True."
)


class WebRTCCollectionsConnection(CollectionsConnection):
    """Each call that reads or writes a collection raises
    ``NotImplementedError``."""

    def create(self, prefix: str, tag: str, content_hash: str, owner_email: str) -> str:
        raise NotImplementedError(DATASETS_NOT_BUILT_MESSAGE)

    def mark_shared_with_any(self, prefix: str, tag: str, content_hash: str) -> None:
        raise NotImplementedError(DATASETS_NOT_BUILT_MESSAGE)

    def grant_read(
        self, prefix: str, tag: str, content_hash: str, users: list[str]
    ) -> None:
        raise NotImplementedError(DATASETS_NOT_BUILT_MESSAGE)

    def upload(
        self, prefix: str, tag: str, content_hash: str, files: dict[str, bytes]
    ) -> None:
        raise NotImplementedError(DATASETS_NOT_BUILT_MESSAGE)

    def list_mine_with_permissions(self, prefix: str) -> list[FileCollection]:
        raise NotImplementedError(DATASETS_NOT_BUILT_MESSAGE)

    def delete(self, prefix: str, tag: str) -> None:
        raise NotImplementedError(DATASETS_NOT_BUILT_MESSAGE)

    def delete_by_handle(self, handle: str) -> None:
        raise NotImplementedError(DATASETS_NOT_BUILT_MESSAGE)

    def list_shared_with_me(self, prefix: str) -> list[dict]:
        raise NotImplementedError(DATASETS_NOT_BUILT_MESSAGE)

    def list_files(
        self, prefix: str, tag: str, content_hash: str, owner_email: str
    ) -> list[dict]:
        raise NotImplementedError(DATASETS_NOT_BUILT_MESSAGE)

    def fetch_file(self, handle: str) -> bytes:
        raise NotImplementedError(DATASETS_NOT_BUILT_MESSAGE)

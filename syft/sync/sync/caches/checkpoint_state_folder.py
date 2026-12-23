"""The local copy of the checkpoint state of one DO: its JSON files, and the
content files they point to. The DS keeps one per DO.
A content file is named by an id and never changes once written. So a new
content never overwrites one that a JSON file still points to, and a stop in
the middle of a save leaves the previous JSON files with all their content.

The same layout, as a tar.gz, is what the DS saves on its Drive.
"""

import io
import tarfile
from collections.abc import Collection, Iterable
from typing import Any, BinaryIO
from uuid import UUID

from pydantic import BaseModel, ConfigDict

from syft.sync.sync.caches.cache_file_writer_connection import CacheFileConnection

CONTENT_FOLDER_NAME = "content"
# The validation context key that gives a loaded model its checkpoint state folder.
CHECKPOINT_STATE_FOLDER_CONTEXT_KEY = "checkpoint_state_folder"


class CheckpointStateFolder(BaseModel):
    """``<path>/<name>.json`` files and the ``<path>/content/<id>`` files they
    point to, in ``connection``."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    connection: CacheFileConnection
    # The folder inside ``connection``.
    path: str

    def validation_context(self) -> dict[str, Any]:
        """The context to validate a model in, so it points to this folder."""
        return {CHECKPOINT_STATE_FOLDER_CONTEXT_KEY: self}

    # --- Content files ---

    def write_content(self, content_id: UUID, source: BinaryIO) -> None:
        """Copy ``source`` to the content file ``content_id``, in chunks."""
        self.connection.write_file_from(self._content_path(content_id), source)

    def open_content(self, content_id: UUID) -> BinaryIO:
        return self.connection.open_file(self._content_path(content_id))

    def content_size(self, content_id: UUID) -> int:
        return self.connection.file_size(self._content_path(content_id))

    def delete_content(self, content_id: UUID) -> None:
        self.connection.delete_file(self._content_path(content_id))

    def missing_content(self, content_ids: Iterable[UUID]) -> list[UUID]:
        """The ids of ``content_ids`` that have no content file."""
        file_names = set(self._content_file_names())
        return [i for i in content_ids if str(i) not in file_names]

    def delete_content_except(self, content_ids: Iterable[UUID]) -> None:
        """Delete every file in ``content/`` but those of
        ``content_ids``: the content no JSON file points to, and temporary
        files, which a stop in the middle of a save leaves behind."""
        kept_names = {str(i) for i in content_ids}
        for name in self._content_file_names():
            if name not in kept_names:
                self.connection.delete_file(self._content_path(name))

    def _content_file_names(self) -> list[str]:
        return self.connection.file_names(f"{self.path}/{CONTENT_FOLDER_NAME}")

    def _content_path(self, content_id: UUID | str) -> str:
        return f"{self.path}/{CONTENT_FOLDER_NAME}/{content_id}"

    # --- JSON files ---

    def write_json(self, name: str, data: bytes) -> None:
        """Write the JSON file ``name``. It holds the new data or the previous
        data after a stop, never part of it."""
        self.connection.write_file_from(f"{self.path}/{name}", io.BytesIO(data))

    def read_json(self, name: str) -> bytes:
        with self.connection.open_file(f"{self.path}/{name}") as f:
            return f.read()

    def has_json(self, name: str) -> bool:
        return self.connection.has_file(f"{self.path}/{name}")

    def delete_json(self, name: str) -> None:
        self.connection.delete_file(f"{self.path}/{name}")


def write_content_archive(
    target: BinaryIO,
    json_name: str,
    json_data: bytes,
    folder: CheckpointStateFolder,
    content_ids: Iterable[UUID],
) -> None:
    """Write a tar.gz to ``target`` of ``json_data`` as ``json_name``, and of
    each content file of ``content_ids`` in ``folder`` as ``content/<id>``,
    one file at a time."""
    with tarfile.open(fileobj=target, mode="w|gz") as tar:
        add_archive_member(tar, json_name, len(json_data), io.BytesIO(json_data))
        for content_id in content_ids:
            with folder.open_content(content_id) as content:
                add_archive_member(
                    tar,
                    content_member_name(content_id),
                    folder.content_size(content_id),
                    content,
                )


def read_content_archive(
    source: BinaryIO, json_names: Collection[str], folder: CheckpointStateFolder
) -> dict[str, bytes]:
    """Write each ``content/<id>`` member of the tar.gz ``source`` to
    ``folder``, one at a time, and return the members named in
    ``json_names``, by name.

    Raises:
        ValueError: if the archive holds a member with any other name.
        tarfile.TarError: if ``source`` is not a tar.gz.
    """
    json_by_name: dict[str, bytes] = {}
    with tarfile.open(fileobj=source, mode="r|gz") as tar:
        for member in tar:
            data = tar.extractfile(member)
            content_id = _content_id(member)
            if member.isfile() and member.name in json_names:
                json_by_name[member.name] = data.read()
            elif content_id is not None:
                folder.write_content(content_id, data)
            else:
                raise ValueError(f"The archive holds an unknown file {member.name!r}.")
    return json_by_name


def content_member_name(content_id: UUID) -> str:
    """The name of the archive member that holds the content file ``content_id``."""
    return f"{CONTENT_FOLDER_NAME}/{content_id}"


def add_archive_member(
    tar: tarfile.TarFile, name: str, size: int, data: BinaryIO
) -> None:
    """Add the ``size`` bytes of ``data`` to ``tar`` as the file ``name``."""
    info = tarfile.TarInfo(name=name)
    info.size = size
    tar.addfile(info, data)


def _content_id(member: tarfile.TarInfo) -> UUID | None:
    """The id of a ``content/<id>`` file member, or None for any other member."""
    folder_name, _, file_name = member.name.partition("/")
    if folder_name != CONTENT_FOLDER_NAME or not member.isfile():
        return None
    try:
        content_id = UUID(file_name)
    except ValueError:
        return None
    # Only the plain spelling, so the member name is the file name it gets.
    return content_id if str(content_id) == file_name else None

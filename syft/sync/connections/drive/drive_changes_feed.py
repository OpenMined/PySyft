"""Drive's changes feed: the files this account can see that changed since a bookmark.

Drive's search finds a file that another account owns only once the file is in
this account's search index. On a Workspace account that took 1-2 minutes after
the file was shared. The changes feed showed the same share within seconds.
"""

import warnings

from syft.sync.connections.drive.drive_cache import DriveFileMetadata
from syft.sync.connections.drive.gdrive_client import GDriveClient
from syft.sync.connections.drive.gdrive_retry import execute_with_retries

CHANGES_PAGE_SIZE = 1000
CHANGE_FIELDS = (
    "nextPageToken, newStartPageToken, changes(fileId, removed, "
    "file(name, mimeType, trashed, owners(emailAddress), parents))"
)
LATE_BOOKMARK_WARNING = (
    "The Drive changes feed took its bookmark only now, so files that peers "
    "shared before now are found only by search, which can take minutes."
)


class DriveChangesFeedAPI:
    """A bookmark in the changes feed of one account.

    Each read returns the changes since the bookmark and moves it on. A file that
    changed before the bookmark was taken is not in the feed.
    """

    def __init__(self, client: GDriveClient):
        self._client = client
        self._bookmark: str | None = None

    def take_bookmark(self) -> None:
        """Put the bookmark at the latest change of the account (1 API call)."""
        changes = self._client.drive_service.changes()
        start_page = execute_with_retries(changes.getStartPageToken())
        self._bookmark = start_page["startPageToken"]

    def read_new_changes(self) -> list[DriveFileMetadata]:
        """The changes since the bookmark, from every page. Then the bookmark
        moves to the end, so the next read returns only newer changes.

        Without a bookmark, takes one, warns and returns no changes.
        """
        if self._bookmark is None:
            self.take_bookmark()
            warnings.warn(LATE_BOOKMARK_WARNING)
            return []
        file_changes: list[DriveFileMetadata] = []
        page_token = self._bookmark
        while True:
            page = execute_with_retries(
                self._client.drive_service.changes().list(
                    pageToken=page_token,
                    fields=CHANGE_FIELDS,
                    pageSize=CHANGES_PAGE_SIZE,
                )
            )
            file_changes.extend(
                _drive_file_metadata(entry) for entry in page["changes"]
            )
            if "nextPageToken" not in page:
                self._bookmark = page["newStartPageToken"]
                return file_changes
            page_token = page["nextPageToken"]


def _drive_file_metadata(entry: dict) -> DriveFileMetadata:
    """The ``DriveFileMetadata`` of one entry of a ``changes().list`` page."""
    file = entry.get("file")
    if entry.get("removed") or file is None or file.get("trashed"):
        return DriveFileMetadata(file_id=entry["fileId"], removed=True)
    return DriveFileMetadata.from_drive_file({**file, "id": entry["fileId"]})

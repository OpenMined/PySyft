"""The Google Drive login of a client."""

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from syft.sync.connections.base_connection import TransportLogin
from syft.sync.connections.drive.drive_cached_client import DriveCachedClient
from syft.sync.login_utils import handle_potential_version_mismatches_on_login
from syft.sync.utils.syftbox_utils import lowercase_email

if TYPE_CHECKING:
    from syft.sync.connections.drive.grdrive_config import GdriveConnectionConfig


@dataclass(frozen=True)
class DriveLogin(TransportLogin):
    """The Google Drive login of a client: the OAuth token of ``email``."""

    email: str
    # None: Drive uses the Google login of the Colab notebook.
    token_path: Path | None
    syftbox_folder: Path

    @classmethod
    def from_config(
        cls, config: "GdriveConnectionConfig", email: str, syftbox_folder: Path
    ) -> "DriveLogin":
        return cls(email, config.token_path, syftbox_folder)

    def sign_in(self) -> None:
        """Check that the login works, and that it is the Google account of
        ``email``. On Colab, this signs in to Google.

        Raises:
            ValueError: The login is another Google account.
        """
        drive_client = DriveCachedClient.from_token_path(
            self.email,
            self.token_path,
            warm_syftbox_folder_id_cache=False,
            bookmark_at_build=False,
        )
        account = drive_client.authenticated_email()
        if lowercase_email(account) != self.email:
            raise ValueError(
                f"Token/email mismatch: login was called with email={self.email!r} "
                f"but the provided token authenticates as {account!r}. "
                f"Check that the token file matches the email."
            )

    def check_versions(self) -> bool:
        """Check the version files of the client, on Google Drive and on disk,
        against the installed syft. This can prompt, and delete the state.

        Returns:
            Whether a version mismatch kept the data, so the state needs a
            repair.
        """
        return handle_potential_version_mismatches_on_login(
            self.email, self.token_path, self.syftbox_folder
        )

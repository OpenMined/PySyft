"""The Firebase login of a WebRTC client."""

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from syft.sync.connections.base_connection import TransportLogin
from syft.sync.connections.webrtc.firebase.auth import (
    firebase_session_path,
    session_is_refused,
    sign_in_with_emailed_link,
)
from syft.sync.connections.webrtc.firebase.project import FirebaseProject

if TYPE_CHECKING:
    from syft.sync.connections.webrtc.webrtc_config import WebRTCConfig


@dataclass(frozen=True)
class FirebaseLogin(TransportLogin):
    """The Firebase login of a client: a session of ``email`` for the project
    of ``webrtc_config``, saved in the syftbox."""

    email: str
    webrtc_config: "WebRTCConfig"
    syftbox_folder: Path

    @classmethod
    def from_config(
        cls, config: "WebRTCConfig", email: str, syftbox_folder: Path
    ) -> "FirebaseLogin":
        return cls(email, config, syftbox_folder)

    def sign_in(self) -> None:
        """Sign in with an emailed link, if this machine has no session for
        the project, or Firebase refuses the saved one. The link signs in
        ``email``, so the session is always the account of ``email``."""
        project = FirebaseProject.from_config(self.webrtc_config)
        session_path = firebase_session_path(self.syftbox_folder, project.project_id)
        if session_path.exists() and session_is_refused(project, session_path):
            session_path.unlink()
        if not session_path.exists():
            sign_in_with_emailed_link(
                project, self.email, session_path, lambda: _ask_sign_in_link(self.email)
            )

    def handle_version_mismatches(self) -> bool:
        """Return False: a client whose peering goes through Firebase has no
        version check yet."""
        return False


def _ask_sign_in_link(email: str) -> str:
    return input(f"We sent a sign-in link to {email}. Paste the link here: ")

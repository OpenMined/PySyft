"""The Google Drive login checks that its token is the Google account of the
login email."""

import pytest

from syft.sync.connections.drive.drive_login import DriveLogin
from syft.sync.connections.drive.drive_cached_client import DriveCachedClient
from syft.sync.connections.drive.mock_drive_service import (
    MockDriveBackingStore,
    MockDriveService,
)

EMAIL = "ds@example.com"
OTHER_ACCOUNT = "someone-else@gmail.com"


def make_drive_tokens_authenticate_as(monkeypatch, account: str) -> None:
    """Make every Drive token authenticate as ``account``, on a mock Drive."""

    def from_token_path(email, token_path):
        mock_service = MockDriveService(MockDriveBackingStore(), account)
        return DriveCachedClient.from_service(account, mock_service)

    monkeypatch.setattr(DriveCachedClient, "from_token_path", from_token_path)


def test_drive_sign_in_passes_for_own_account(tmp_path, monkeypatch):
    make_drive_tokens_authenticate_as(monkeypatch, EMAIL)

    DriveLogin(EMAIL, tmp_path / "token.json", tmp_path).sign_in()


def test_drive_sign_in_raises_for_other_account(tmp_path, monkeypatch):
    make_drive_tokens_authenticate_as(monkeypatch, OTHER_ACCOUNT)

    with pytest.raises(ValueError, match="Token/email mismatch") as exc_info:
        DriveLogin(EMAIL, tmp_path / "token.json", tmp_path).sign_in()

    msg = str(exc_info.value)
    assert EMAIL in msg
    assert OTHER_ACCOUNT in msg


def test_drive_sign_in_ignores_case_of_account(tmp_path, monkeypatch):
    make_drive_tokens_authenticate_as(monkeypatch, EMAIL.upper())

    DriveLogin(EMAIL, tmp_path / "token.json", tmp_path).sign_in()

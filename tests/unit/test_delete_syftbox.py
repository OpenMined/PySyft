"""Tests for version mismatch check and delete_syftbox utilities."""

from pathlib import Path
from unittest.mock import patch

from syft.sync import syftbox_manager
from syft.sync.login_utils import handle_potential_version_mismatches_on_login
from syft.sync.syftbox_manager import SyftboxManager
from tests.unit.test_sync_manager import path_for_job
from tests.unit.utils import grant_job_inbox_access
from syft.sync.version.version_info import VersionInfo
from syft.sync.connections.drive.drive_connections import drive_cached_client_of


EMAIL = "test@example.com"
TOKEN_PATH = Path("/fake/token.json")
LOCAL_SYFTBOX_PATH = Path("/fake/SyftBox_test@example.com")
# Short, so that a reset with an offline peer waits little for receipts.
SHORT_DELIVERY_TIMEOUT_SECONDS = 0.05


def _old_version_info() -> VersionInfo:
    return VersionInfo(
        syft_client_version="0.0.1",
        min_supported_syft_client_version="0.0.1",
        protocol_version="1.0.0",
        min_supported_protocol_version="1.0.0",
    )


class TestVersionMismatchCheck:
    @patch("syft.sync.login_utils.delete_remote_syftbox")
    @patch("syft.sync.login_utils.delete_local_syftbox")
    @patch("syft.sync.login_utils._prompt_mismatch", return_value="2")
    @patch("syft.sync.login_utils._read_remote_version")
    @patch("syft.sync.login_utils.read_local_version")
    def test_delete_all(
        self,
        mock_read_local,
        mock_read_remote,
        mock_prompt,
        mock_delete_local,
        mock_delete_remote,
    ):
        """Mismatch + choice 2 (delete all) → local + remote deleted."""
        mock_read_local.return_value = _old_version_info()
        mock_read_remote.return_value = _old_version_info()

        handle_potential_version_mismatches_on_login(
            EMAIL, TOKEN_PATH, LOCAL_SYFTBOX_PATH
        )

        mock_delete_local.assert_called_once()
        mock_delete_remote.assert_called_once()

    @patch("syft.sync.login_utils.delete_remote_syftbox")
    @patch("syft.sync.login_utils.delete_local_syftbox")
    @patch("syft.sync.login_utils._prompt_mismatch", return_value="1")
    @patch("syft.sync.login_utils._read_remote_version")
    @patch("syft.sync.login_utils.read_local_version")
    def test_continue_keeps_local_and_remote(
        self,
        mock_read_local,
        mock_read_remote,
        mock_prompt,
        mock_delete_local,
        mock_delete_remote,
    ):
        """Mismatch + choice 1 (continue) → no deletes; data is kept for repair."""
        mock_read_local.return_value = _old_version_info()
        mock_read_remote.return_value = _old_version_info()

        handle_potential_version_mismatches_on_login(
            EMAIL, TOKEN_PATH, LOCAL_SYFTBOX_PATH
        )

        mock_delete_local.assert_not_called()
        mock_delete_remote.assert_not_called()

    @patch("syft.sync.login_utils.sys.exit")
    @patch("syft.sync.login_utils.delete_remote_syftbox")
    @patch("syft.sync.login_utils.delete_local_syftbox")
    @patch("syft.sync.login_utils._prompt_mismatch", return_value="3")
    @patch("syft.sync.login_utils._read_remote_version")
    @patch("syft.sync.login_utils.read_local_version")
    def test_quit_exits_without_delete(
        self,
        mock_read_local,
        mock_read_remote,
        mock_prompt,
        mock_delete_local,
        mock_delete_remote,
        mock_exit,
    ):
        """Mismatch + choice 3 (quit) → exit, no deletes."""
        mock_read_local.return_value = _old_version_info()
        mock_read_remote.return_value = _old_version_info()
        mock_exit.side_effect = SystemExit(0)

        try:
            handle_potential_version_mismatches_on_login(
                EMAIL, TOKEN_PATH, LOCAL_SYFTBOX_PATH
            )
        except SystemExit:
            pass

        mock_delete_local.assert_not_called()
        mock_delete_remote.assert_not_called()
        mock_exit.assert_called_once_with(0)

    @patch("syft.sync.login_utils._read_remote_version")
    @patch("syft.sync.login_utils.read_local_version")
    def test_no_mismatch_no_prompt(self, mock_read_local, mock_read_remote):
        """Both versions match installed → no prompt."""
        mock_read_local.return_value = VersionInfo.current()
        mock_read_remote.return_value = VersionInfo.current()

        handle_potential_version_mismatches_on_login(
            EMAIL, TOKEN_PATH, LOCAL_SYFTBOX_PATH
        )


class TestPromptWithoutATerminal:
    """A notebook or a scheduled run has no terminal to answer the prompt."""

    @patch("syft.sync.login_utils.sys.stdin")
    def test_no_terminal_keeps_data_and_continues(self, mock_stdin):
        # Choice 1 keeps every file and changes nothing, so it is safe to take
        # without an answer. A prompt would stop the run instead.
        from syft.sync.login_utils import _prompt_mismatch

        mock_stdin.isatty.return_value = False
        with patch("builtins.input", side_effect=AssertionError("must not prompt")):
            assert _prompt_mismatch(_old_version_info(), _old_version_info()) == "1"

    @patch("syft.sync.login_utils.sys.stdin")
    def test_a_terminal_still_asks(self, mock_stdin):
        from syft.sync.login_utils import _prompt_mismatch

        mock_stdin.isatty.return_value = True
        with patch("builtins.input", return_value="2"):
            assert _prompt_mismatch(_old_version_info(), _old_version_info()) == "2"


def _query_files(cached_client, name_contains):
    """Query mock drive for files/folders whose name contains a substring."""
    q = f"name contains '{name_contains}' and trashed=false"
    results = (
        cached_client.client.drive_service.files()
        .list(q=q, fields="files(id, name)")
        .execute()
    )
    return results.get("files", [])


class TestDeleteSyftboxImport:
    def test_importable_from_top_level(self):
        from syft import (
            delete_syftbox,
            delete_local_syftbox,
            delete_remote_syftbox,
        )

        assert callable(delete_syftbox)
        assert callable(delete_local_syftbox)
        assert callable(delete_remote_syftbox)


class TestOrphanedMessageFiles:
    def test_proposal_in_do_archive_not_found(self):
        ds_manager, _, archived = _archive_one_proposal()

        found = _owner_store(ds_manager).find_orphaned_syft_files()

        assert archived
        assert not set(archived) & set(found)

    def test_proposal_moved_to_root_by_do_delete_found(self):
        ds_manager, do_manager, archived = _archive_one_proposal()
        do_manager.delete_syftbox(broadcast_delete_events=False)

        found = _owner_store(ds_manager).find_orphaned_syft_files()

        assert archived
        assert set(archived) <= set(found)

    def test_proposal_moved_to_root_when_do_deletes_syftbox_folder_only(self):
        ds_manager, do_manager, archived = _archive_one_proposal()
        do_cached_client = _cached_client(do_manager)
        archive_id = do_cached_client.get_archive_folder_id(ds_manager.email)
        do_cached_client.client.drive_service.files().delete(
            fileId=do_cached_client.get_syftbox_folder_id()
        ).execute()

        found = _owner_store(ds_manager).find_orphaned_syft_files()

        assert (
            archive_id not in do_cached_client.client.drive_service._backing_store.files
        )
        assert archived
        assert set(archived) <= set(found)

    def test_untagged_file_in_root_not_found(self):
        ds_manager, _, _ = _archive_one_proposal()
        drive = _cached_client(ds_manager).client.drive_service
        user_file = drive.files().create(body={"name": "checkpoint_final.pt"}).execute()

        found = _owner_store(ds_manager).find_orphaned_syft_files()

        assert user_file["id"] not in found

    def test_syftbox_folder_not_found(self):
        ds_manager, _, _ = _archive_one_proposal()
        ds_cached_client = _cached_client(ds_manager)

        found = _owner_store(ds_manager).find_orphaned_syft_files()

        assert ds_cached_client.get_syftbox_folder_id() not in found


def _cached_client(manager: SyftboxManager):
    return drive_cached_client_of(manager._connection_router.connections)


def _owner_store(manager: SyftboxManager):
    return manager._connection_router.connections.owner_store_con


def _archive_one_proposal():
    """Pair a DS and a DO, and let the DO archive one DS proposal.

    The DS still owns the archived proposal, in a DO folder it cannot see.
    """
    ds_manager, do_manager = SyftboxManager.pair_with_mock_drive_service_connection()
    ds_manager._send_file_change(f"{do_manager.email}/shared/x.txt", "hi")
    do_manager.sync()
    do_cached_client = _cached_client(do_manager)
    archive_id = do_cached_client.get_archive_folder_id(ds_manager.email)
    archived = [
        m["id"] for m in do_cached_client.get_file_metadatas_from_folder(archive_id)
    ]
    return ds_manager, do_manager, archived


def test_delete_syftbox_names_offline_peer_without_receipts(capsys, monkeypatch):
    monkeypatch.setattr(
        syftbox_manager, "DELIVERY_TIMEOUT_SECONDS", SHORT_DELIVERY_TIMEOUT_SECONDS
    )
    ds_manager, do_manager = (
        SyftboxManager.pair_with_mock_drive_and_mock_webrtc_connection(
            use_in_memory_cache=False
        )
    )
    grant_job_inbox_access(do_manager, ds_manager.email)
    job_path = path_for_job(do_manager.email, ds_manager.email)
    ds_manager._send_file_change(job_path, "Hello, world!")
    do_manager.sync()
    ds_manager.close()

    do_manager.delete_syftbox()

    output = capsys.readouterr().out
    assert f"keep the files of {do_manager.email}: {ds_manager.email}" in output


def test_message_after_delete_syftbox_makes_no_folder():
    ds_manager, do_manager = (
        SyftboxManager.pair_with_mock_drive_and_mock_webrtc_connection(
            use_in_memory_cache=False
        )
    )
    grant_job_inbox_access(do_manager, ds_manager.email)
    job_path = path_for_job(do_manager.email, ds_manager.email)

    do_manager.delete_syftbox()
    ds_manager._send_file_change(job_path, "Hello, world!")

    assert not do_manager.syftbox_folder.exists()

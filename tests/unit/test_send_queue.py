"""The DS saves each push before it sends it, so a dropped connection or a
stopped kernel does not lose a submission."""

import gc
import json
from pathlib import Path
from uuid import uuid4

import httplib2
import pytest

from syft.sync.connections.connection_router import ConnectionRouter
from syft.sync.connections.drive.drive_p2p import DriveP2PConnection
from syft.sync.connections.exceptions import ConnectionUnavailableError
from syft.sync.connections.types import MessageKind
from syft.sync.messages.proposed_filechange import ProposedFileChange
from syft.sync.peers.peer import PeerState
from syft.sync.syftbox_manager import SyftboxManager, SyftboxManagerConfig
from syft.sync.sync import datasite_watcher_syncer
from syft.sync.sync.send_queue import (
    SEND_QUEUE_ENTRY_VERSION,
    SendQueue,
    split_by_size,
)
from tests.unit.test_persisted_cache import _pair_with_unsent_do_file
from tests.unit.test_sync_manager import path_for_job
from tests.unit.utils import grant_job_inbox_access


class _Stopped(Exception):
    """The process stopped."""


def _drop_connection(monkeypatch) -> None:
    def fail(self, recipient, filename, data):
        raise httplib2.ServerNotFoundError("Unable to find the server")

    monkeypatch.setattr(DriveP2PConnection, "watcher_send_raw_bytes_to_inbox", fail)


def _restart(ds_manager) -> SyftboxManager:
    """A new DS manager on the folder and the Drive of ``ds_manager``."""
    config = SyftboxManagerConfig._base_config_for_testing(
        email=ds_manager.email,
        syftbox_folder=ds_manager.syftbox_folder,
        has_ds_role=True,
    )
    return SyftboxManager.from_config(config, ds_manager._connection_router.connections)


def _accepted_contents(do_manager) -> list[str]:
    return [
        str(e.content)
        for msg in do_manager._get_all_accepted_events_do()
        for e in msg.events
    ]


def _accepted_contents_by_name(do_manager) -> dict[str, str | bytes]:
    return {
        e.path_in_datasite.name: e.content
        for msg in do_manager._get_all_accepted_events_do()
        for e in msg.events
    }


def _proposed_messages(ds_manager, do_manager) -> list:
    return do_manager._connection_router.connections.p2p_con.receive(
        ds_manager.email, MessageKind.PROPOSED_CHANGES
    )


def _write_job_files(ds_manager, do_manager, contents: dict[str, str | bytes]):
    """Write the files of a job in the DS's syftbox, and return its folder."""
    job_dir = Path(ds_manager.syftbox_folder) / path_for_job(
        do_manager.email, ds_manager.email, "my.job"
    )
    job_dir.mkdir(parents=True)
    for name, content in contents.items():
        if isinstance(content, bytes):
            (job_dir / name).write_bytes(content)
        else:
            (job_dir / name).write_text(content)
    return job_dir


def _pair_with_job_inbox(encryption: bool = False, use_in_memory_cache: bool = True):
    ds_manager, do_manager = SyftboxManager.pair_with_mock_drive_service_connection(
        encryption=encryption, use_in_memory_cache=use_in_memory_cache
    )
    grant_job_inbox_access(do_manager, ds_manager.email)
    return ds_manager, do_manager, path_for_job(do_manager.email, ds_manager.email)


def _save_later_version_entry(send_queue: SendQueue, recipient: str) -> int:
    """Save a push to ``recipient`` as a later client writes it, and return
    that later version."""
    send_queue.add(recipient, [Path("a.txt")])
    entry_path = next(send_queue.recipient_folder(recipient).iterdir())
    later_version = SEND_QUEUE_ENTRY_VERSION + 1
    data = json.loads(entry_path.read_text())
    data.update(version=later_version, new_setting=True)
    entry_path.write_text(json.dumps(data))
    return later_version


def test_failed_upload_sent_by_sync_after_restart(monkeypatch):
    ds_manager, do_manager, file_path = _pair_with_job_inbox()
    with monkeypatch.context() as m:
        _drop_connection(m)
        with pytest.raises(ConnectionUnavailableError, match="is saved"):
            ds_manager._send_file_change(file_path, "job")

    _restart(ds_manager).sync()
    do_manager.sync()
    assert "job" in _accepted_contents(do_manager)


def test_crash_after_upload_applies_once(monkeypatch):
    ds_manager, do_manager, file_path = _pair_with_job_inbox()

    def stop(self, recipient, entry_ids, paths):
        raise _Stopped()

    with monkeypatch.context() as m:
        m.setattr(SendQueue, "remove_paths", stop)
        with pytest.raises(_Stopped):
            ds_manager._send_file_change(file_path, "job")
    do_manager.sync()

    # The restarted DS uploads the saved file again. The DO refuses the copy:
    # its old hash is no longer the hash of the file.
    _restart(ds_manager).sync()
    with pytest.warns(UserWarning, match="Archived proposed change"):
        do_manager.sync()
    assert _accepted_contents(do_manager).count("job") == 1


def test_push_holds_one_copy_of_content_during_upload(monkeypatch):
    """While a push uploads, only the message it reads from disk holds the
    content of the files."""
    ds_manager, _, file_path = _pair_with_job_inbox()
    content = f"job {uuid4().hex}"
    (ds_manager.syftbox_folder / file_path).parent.mkdir(parents=True)
    (ds_manager.syftbox_folder / file_path).write_text(content)
    copies_during_upload = []

    def count_copies(self, recipient, message):
        gc.collect()
        copies_during_upload.append(
            sum(
                isinstance(o, ProposedFileChange) and o.content == content
                for o in gc.get_objects()
            )
        )

    monkeypatch.setattr(
        ConnectionRouter, "watcher_send_proposed_file_changes_message", count_copies
    )
    syncer = ds_manager.datasite_watcher_syncer
    assert syncer is not None

    syncer.push_file_changes([Path(file_path)])

    assert copies_during_upload == [1]


def test_send_queue_saves_paths_not_content(monkeypatch):
    ds_manager, do_manager, file_path = _pair_with_job_inbox()
    content = f"job {uuid4().hex}"
    with monkeypatch.context() as m:
        _drop_connection(m)
        with pytest.raises(ConnectionUnavailableError):
            ds_manager._send_file_change(file_path, content)

    send_queue = ds_manager.datasite_watcher_syncer.send_queue
    [entry_id] = send_queue.entry_ids_in_datasite(do_manager.email)
    entry = send_queue.read_entry(do_manager.email, entry_id)
    assert entry.paths == [Path(file_path).relative_to(do_manager.email)]
    saved = [p.read_text() for p in send_queue.folder.rglob("*") if p.is_file()]
    assert not any(content in text for text in saved)


def test_job_saved_as_one_push_sent_as_one_message(monkeypatch):
    ds_manager, do_manager, _ = _pair_with_job_inbox()
    names = ("run.sh", "main.py", "config.yaml")
    job_dir = _write_job_files(ds_manager, do_manager, {n: n for n in names})

    with monkeypatch.context() as m:
        _drop_connection(m)
        with pytest.raises(ConnectionUnavailableError):
            ds_manager.push_job_files(job_dir)
    send_queue = ds_manager.datasite_watcher_syncer.send_queue
    [entry_id] = send_queue.entry_ids_in_datasite(do_manager.email)
    assert len(send_queue.read_entry(do_manager.email, entry_id).paths) == 3

    ds_manager.sync()
    assert len(_proposed_messages(ds_manager, do_manager)) == 1


def test_saved_pushes_sent_as_one_message(monkeypatch):
    ds_manager, do_manager, _ = _pair_with_job_inbox()
    with monkeypatch.context() as m:
        _drop_connection(m)
        for name in ("a.job", "b.job"):
            path = path_for_job(do_manager.email, ds_manager.email, name)
            with pytest.raises(ConnectionUnavailableError):
                ds_manager._send_file_change(path, name)

    ds_manager.sync()
    assert len(_proposed_messages(ds_manager, do_manager)) == 1


def test_push_over_max_size_resumes_after_failed_message(monkeypatch):
    """A push bigger than the max size goes in several messages. When one
    fails, the files already sent leave the queue and the rest wait."""
    monkeypatch.setattr(datasite_watcher_syncer, "MAX_MESSAGE_SIZE", 10)
    ds_manager, do_manager, _ = _pair_with_job_inbox()
    job_dir = _write_job_files(
        ds_manager, do_manager, {"a.py": "a" * 8, "b.py": "b" * 8}
    )
    send_message = ConnectionRouter.watcher_send_proposed_file_changes_message
    sent = []

    def fail_second_message(self, recipient, message):
        if sent:
            raise ConnectionUnavailableError("Unable to find the server")
        send_message(self, recipient, message)
        sent.append(message)

    with monkeypatch.context() as m:
        m.setattr(
            ConnectionRouter,
            "watcher_send_proposed_file_changes_message",
            fail_second_message,
        )
        with pytest.raises(ConnectionUnavailableError):
            ds_manager.push_job_files(job_dir)
    send_queue = ds_manager.datasite_watcher_syncer.send_queue
    [entry_id] = send_queue.entry_ids_in_datasite(do_manager.email)
    [waiting] = send_queue.read_entry(do_manager.email, entry_id).paths
    # The filesystem decides which file goes first.
    [sent_message] = sent
    [sent_change] = sent_message.proposed_file_changes
    assert {sent_change.path_in_datasite.name, waiting.name} == {"a.py", "b.py"}

    ds_manager.sync()
    do_manager.sync()
    contents = _accepted_contents_by_name(do_manager)
    assert contents["a.py"] == "a" * 8
    assert contents["b.py"] == "b" * 8


def test_offline_edits_send_latest_content(monkeypatch):
    ds_manager, do_manager, file_path = _pair_with_job_inbox()
    with monkeypatch.context() as m:
        _drop_connection(m)
        for content in ["first", "second"]:
            with pytest.raises(ConnectionUnavailableError):
                ds_manager._send_file_change(file_path, content)

    ds_manager.sync()
    do_manager.sync()
    accepted = _accepted_contents(do_manager)
    assert "second" in accepted
    assert "first" not in accepted


def test_pull_keeps_saved_edit_of_accepted_file(monkeypatch):
    """The DO's copy of the DS's first edit does not overwrite a second edit
    that waits in the send queue."""
    ds_manager, do_manager, file_path = _pair_with_job_inbox(use_in_memory_cache=False)
    ds_manager._send_file_change(file_path, "first")
    do_manager.sync()
    with monkeypatch.context() as m:
        _drop_connection(m)
        with pytest.raises(ConnectionUnavailableError):
            ds_manager._send_file_change(file_path, "second")

    ds_manager.sync()
    do_manager.sync()
    assert _accepted_contents(do_manager)[-1] == "second"


def test_edit_after_restart_sends_latest_content(monkeypatch):
    ds_manager, do_manager, file_path = _pair_with_job_inbox()
    with monkeypatch.context() as m:
        _drop_connection(m)
        with pytest.raises(ConnectionUnavailableError):
            ds_manager._send_file_change(file_path, "first")

    restarted = _restart(ds_manager)
    restarted.load_peers()
    (restarted.syftbox_folder / file_path).write_text("second")
    restarted.datasite_watcher_syncer.on_file_change(file_path)
    do_manager.sync()
    assert "second" in _accepted_contents(do_manager)


def test_file_gone_before_upload_not_sent(monkeypatch):
    ds_manager, do_manager, file_path = _pair_with_job_inbox()
    with monkeypatch.context() as m:
        _drop_connection(m)
        with pytest.raises(ConnectionUnavailableError):
            ds_manager._send_file_change(file_path, "job")
    (ds_manager.syftbox_folder / file_path).unlink()

    with pytest.warns(UserWarning, match="gone"):
        ds_manager.sync()
    send_queue = ds_manager.datasite_watcher_syncer.send_queue
    assert send_queue.entry_ids_in_datasite(do_manager.email) == []


def test_saved_message_encrypted_with_peer_key_at_upload(monkeypatch):
    ds_manager, do_manager, file_path = _pair_with_job_inbox(encryption=True)
    ds_manager.load_peers()
    with monkeypatch.context() as m:
        _drop_connection(m)
        with pytest.raises(ConnectionUnavailableError):
            ds_manager._send_file_change(file_path, "job")

    # The DO boots with a new key, and the DS learns it, as for an enclave.
    do_manager._peer_store.generate_keys()
    new_bundle = do_manager._peer_store.get_public_bundle()
    ds_manager._peer_store.set_peer_bundle(do_manager.email, new_bundle)
    ds_manager._connection_router.update_peer_state(
        do_manager.email, PeerState.ACCEPTED.value, public_encryption_bundle=new_bundle
    )

    ds_manager.sync()
    do_manager.sync()
    assert "job" in _accepted_contents(do_manager)


def test_upload_sends_text_and_binary_files():
    ds_manager, do_manager, _ = _pair_with_job_inbox()
    job_dir = _write_job_files(
        ds_manager, do_manager, {"a.txt": "é", "b.bin": b"\x00\xff"}
    )

    ds_manager.push_job_files(job_dir)
    do_manager.sync()
    contents = _accepted_contents_by_name(do_manager)
    assert contents["a.txt"] == "é"
    assert contents["b.bin"] == b"\x00\xff"


def test_split_by_size_keeps_big_file_alone():
    sized_paths = [(Path("a"), 4), (Path("b"), 4), (Path("big"), 20), (Path("c"), 4)]

    groups = split_by_size(sized_paths, max_size=10)

    assert groups == [[Path("a"), Path("b")], [Path("big")], [Path("c")]]


def test_remove_paths_keeps_push_saved_later(tmp_path):
    send_queue = SendQueue(tmp_path)
    send_queue.add("do@example.com", [Path("a.txt")])
    listed = send_queue.entry_ids_in_datasite("do@example.com")
    send_queue.add("do@example.com", [Path("a.txt")])

    send_queue.remove_paths("do@example.com", listed, [Path("a.txt")])

    [entry_id] = send_queue.entry_ids_in_datasite("do@example.com")
    assert entry_id not in listed


def test_send_queue_entry_of_later_version_refused(tmp_path):
    send_queue = SendQueue(tmp_path)
    later_version = _save_later_version_entry(send_queue, "do@example.com")
    [entry_id] = send_queue.entry_ids_in_datasite("do@example.com")

    with pytest.raises(ValueError, match=f"version {later_version}"):
        send_queue.read_entry("do@example.com", entry_id)


def test_stuck_message_does_not_block_pull():
    ds_manager, do_manager = _pair_with_unsent_do_file()
    send_queue = ds_manager.datasite_watcher_syncer.send_queue
    _save_later_version_entry(send_queue, do_manager.email)
    do_manager.sync(auto_checkpoint=False)

    with pytest.raises(ValueError, match="version"):
        ds_manager.sync()
    received = ds_manager.syftbox_folder / do_manager.email / "app_data/apis/x/a.py"
    assert received.exists()

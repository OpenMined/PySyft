"""The sender of a proposed change is the peer whose inbox held the message.

The message body carries a `sender_email` field that the sender writes. The DO
must never read identity from that field.

The honest path is covered by test_sync_manager.py, which fails in six places
when this binding breaks.
"""

from syft.sync.messages.proposed_filechange import (
    ProposedFileChange,
    ProposedFileChangesMessage,
)
from syft.sync.syftbox_manager import SyftboxManager
from syft.sync.connections.drive.drive_connections import drive_cached_client_of


def send_spoofed_message(
    ds_manager: SyftboxManager,
    do_email: str,
    claimed_email: str,
    path: str,
    datasite_email: str | None = None,
) -> None:
    """Put a message in the DO's inbox that claims ``claimed_email`` as sender,
    with a change to ``datasite_email``: by default the DO's datasite."""
    message = ProposedFileChangesMessage(
        sender_email=claimed_email,
        proposed_file_changes=[
            ProposedFileChange(
                old_hash=None,
                path_in_datasite=path,
                content="written by the DS",
                datasite_email=datasite_email or do_email,
            )
        ],
    )
    router = ds_manager.datasite_watcher_syncer.connection_router
    router.watcher_send_proposed_file_changes_message(do_email, message)


def sync_do(do_manager: SyftboxManager) -> None:
    """Sync the DO. A reply to a spoofed address fails, and that is not the point
    of these tests: it happens after the write, so the assertion still reads what
    landed. A DO that drops the message makes no reply and raises nothing."""
    try:
        do_manager.sync()
    except ValueError as exc:
        if "Outbox folder" not in str(exc):
            raise


def written_paths(do_manager: SyftboxManager) -> list[str]:
    do_cached_client = do_manager.datasite_owner_syncer.event_cache.file_connection
    return [str(path) for path, _ in do_cached_client.get_items()]


def test_sender_email_in_body_cannot_claim_the_datasite_owner():
    """A DS that claims the DO's email gets no write access.

    `ACLService.can_access` returns True for the datasite owner, so this claim
    would otherwise bypass every rule in the datasite.
    """
    ds_manager, do_manager = SyftboxManager.pair_with_mock_drive_service_connection()
    do_email = do_manager.email
    path = "owner_only.txt"

    # The DS holds no write grant on this path.
    send_spoofed_message(ds_manager, do_email, do_email, path)
    sync_do(do_manager)

    assert path not in written_paths(do_manager)


def test_spoofed_sender_does_not_name_an_archive_folder():
    """The DO archives a handled message under the peer that sent it.

    `owner_archive_inbox_file` builds the archive folder name from an email,
    and creates the folder. Read that email from the
    transport, so a claim in the body cannot name a folder in the DO's Drive.
    """
    ds_manager, do_manager = SyftboxManager.pair_with_mock_drive_service_connection()
    do_email = do_manager.email
    claimed_email = "stranger@openmined.org"

    send_spoofed_message(ds_manager, do_email, claimed_email, "any.txt")
    sync_do(do_manager)

    do_cached_client = drive_cached_client_of(
        do_manager.datasite_owner_syncer.connection_router.connections
    )
    folder_names = [
        f.name
        for f in do_cached_client.client.drive_service._backing_store.files.values()
    ]
    assert not [name for name in folder_names if claimed_email in name]


def test_sender_email_case_does_not_refuse_an_honest_message():
    """The sender email is lowercased when the message is parsed, so an
    uppercase copy of the DS's own email still matches its inbox.

    Without that, the DO refuses the message, and the DS loses the write it has
    a grant for.
    """
    ds_manager, do_manager = SyftboxManager.pair_with_mock_drive_service_connection()
    ds_email = ds_manager.email
    do_email = do_manager.email
    path = "mixed_case.txt"

    do_manager.datasite_owner_syncer.perm_context.open(".").grant_write_access(ds_email)

    send_spoofed_message(ds_manager, do_email, ds_email.upper(), path)
    sync_do(do_manager)

    assert path in written_paths(do_manager)


def test_change_to_other_datasite_dropped():
    """A DS may only propose changes to the datasite whose inbox it writes to.

    The DS holds a write grant on the whole datasite, so only the datasite check
    stops this change.
    """
    ds_manager, do_manager = SyftboxManager.pair_with_mock_drive_service_connection()
    ds_email = ds_manager.email
    do_email = do_manager.email
    path = "other_datasite.txt"

    do_manager.datasite_owner_syncer.perm_context.open(".").grant_write_access(ds_email)

    send_spoofed_message(
        ds_manager, do_email, ds_email, path, datasite_email="victim@openmined.org"
    )
    sync_do(do_manager)

    assert path not in written_paths(do_manager)

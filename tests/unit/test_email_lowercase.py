"""Emails are lowercased where they come in: in each model that reads an email
from outside, and in what users type into `add_peer` and the peer request
methods."""

from syft.sync.messages.proposed_filechange import ProposedFileChangesMessage
from syft.sync.peers.peer import Peer
from syft.sync.syftbox_manager import SyftboxManager, SyftboxManagerConfig
from tests.unit.utils import get_mock_event


def test_model_email_fields_parse_to_lowercase():
    event = get_mock_event("Owner@Example.com/a.txt")
    message = ProposedFileChangesMessage(
        sender_email="DS@Example.com", proposed_file_changes=[]
    )
    peer = Peer(email="DO@Example.com")
    config = SyftboxManagerConfig._base_config_for_testing(email="Owner@Example.com")

    assert event.datasite_email == "owner@example.com"
    assert message.sender_email == "ds@example.com"
    assert peer.email == "do@example.com"
    assert config.email == "owner@example.com"


def test_peer_typed_in_uppercase_stored_in_lowercase():
    ds_manager, do_manager = SyftboxManager.pair_with_mock_drive_service_connection(
        add_peers=False
    )

    ds_manager.add_peer(do_manager.email.upper(), sync=False)
    do_manager.load_peers()
    do_manager.approve_peer_request(ds_manager.email.upper())

    assert [peer.email for peer in ds_manager.peers] == [do_manager.email]
    assert [peer.email for peer in do_manager.peers] == [ds_manager.email]

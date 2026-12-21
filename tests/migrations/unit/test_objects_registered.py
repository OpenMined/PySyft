"""Every versioned syft object is known to the client registry."""

import syft
from syft.migrations.registry import client_registry, own_state_registry
from syft.sync.events.file_change_event import (
    FileChangeEventsMessage,
    FileChangeEventsMessageV0,
)
from syft.sync.messages.proposed_filechange import (
    ProposedFileChangesMessage,
    ProposedFileChangesMessageV0,
)
from syft.sync.version.version_info import VersionInfo, VersionInfoV0
from syft_migration import unregistered_objects, versioned_objects

OBJECTS = {
    "VersionInfo",
    "PeerInfo",
    "FileChangeEventsMessage",
    "ProposedFileChangesMessage",
}
# State that only the client that saved it reads, kept out of what peers see.
OWN_STATE_OBJECTS = {
    "Checkpoint",
    "IncrementalCheckpoint",
    "RollingState",
    "StoredCheckpoint",
    "StoredRollingState",
    "PeerRegistryEntry",
}


def test_versioned_objects_registered_and_aliased():
    # Every object has at least one version registered in the client registry.
    for canonical_name in OBJECTS:
        assert client_registry.versions(canonical_name)

    # The current-version aliases resolve to the latest class of each object.
    assert VersionInfo is VersionInfoV0
    assert FileChangeEventsMessage is FileChangeEventsMessageV0
    assert ProposedFileChangesMessage is ProposedFileChangesMessageV0

    # The protocol schema covers every object and resolves a current version.
    schema = client_registry.compute_protocol_schema()
    assert OBJECTS <= set(schema.supported_versions)
    for canonical_name in OBJECTS:
        assert schema.current_schema(canonical_name=canonical_name)


def test_all_migratable_objects_in_package_are_registered():
    # The scan imports every syft module, so it sees objects that nothing else
    # imports. It also catches an object filed into syft-job's or
    # syft-dataset's registry instead of this one.
    assert len(versioned_objects(syft)) >= len(OBJECTS | OWN_STATE_OBJECTS)
    in_neither_registry = set(unregistered_objects(client_registry, syft)) & set(
        unregistered_objects(own_state_registry, syft)
    )
    assert in_neither_registry == set()


def test_own_state_objects_registered_but_not_advertised_to_peers():
    assert set(own_state_registry.objects) == OWN_STATE_OBJECTS
    assert not OWN_STATE_OBJECTS & set(
        client_registry.compute_protocol_schema().supported_versions
    )

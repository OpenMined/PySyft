"""PeerRegistryEntry: what a client saves of one peer in SYFT_peers.json.

SYFT_peers.json maps each peer email to an entry, and only the clients of the
account that owns the file read it. Each entry carries its own version: the
file stays a flat map, so that a client of syft 0.10.2 on the same account still
reads it.
"""

import json
from typing import Optional

from syft_migration import MigratableObject

from syft.migrations import load_own_state, own_state_registry
from syft.sync.peers.peer import PeerState

PEER_REGISTRY_ENTRY_CANONICAL_NAME = "PeerRegistryEntry"
# syft 0.10.2 and earlier saved an entry without a version, in the shape of V1.
UNVERSIONED_ENTRY_VERSION = 1


class PeerRegistryEntryV1(MigratableObject, registry=own_state_registry):
    """A peer in SYFT_peers.json: its state, and the key bundle it published."""

    canonical_name: str = PEER_REGISTRY_ENTRY_CANONICAL_NAME
    version: str = "1"

    state: PeerState
    public_encryption_bundle: Optional[dict] = None


class PeerRegistryEntryV2(PeerRegistryEntryV1):
    """V2 adds the id of the peer's SyftBox, recorded at peering."""

    version: str = "2"

    syftbox_id: Optional[str] = None


@own_state_registry.migration(PEER_REGISTRY_ENTRY_CANONICAL_NAME, "1", "2")
def _peer_registry_entry_v1_to_v2(entry: PeerRegistryEntryV1) -> PeerRegistryEntryV2:
    # A V1 entry has no SyftBox id: None.
    return PeerRegistryEntryV2.model_validate(
        entry.model_dump(exclude={"canonical_name", "version"})
    )


# Current-version alias: callers always work with the latest PeerRegistryEntry.
PeerRegistryEntry = PeerRegistryEntryV2


def load_peer_registry_entry(entry_fields: dict) -> PeerRegistryEntry:
    """Load one entry of SYFT_peers.json and migrate it to the latest version.

    Raises:
        ValueError: when the entry is not a PeerRegistryEntry this client
            reads, such as one a later client saved, or one with an unknown
            state.
    """
    if "canonical_name" not in entry_fields:
        entry_fields = {**entry_fields, "version": UNVERSIONED_ENTRY_VERSION}
    return load_own_state(
        json.dumps(entry_fields).encode(), PEER_REGISTRY_ENTRY_CANONICAL_NAME
    )

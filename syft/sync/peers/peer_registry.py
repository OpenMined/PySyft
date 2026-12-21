"""PeerRegistry: what a client saves of its peers, in SYFT_peers.json.

Only the clients of the account that owns the file read it, so it is own state.
syft 0.10.2 saved each peer at the top level of the file, and the version of the
file under ``_meta``. That file loads as version 1.
"""

import json
from typing import Optional

from pydantic import BaseModel, Field
from syft_migration import MigratableObject

from syft.migrations import load_own_state, own_state_registry
from syft.sync.connections.naming import PEERS_META_KEY
from syft.sync.peers.peer import PeerState

PEER_REGISTRY_CANONICAL_NAME = "PeerRegistry"
# The version of a file saved before the registry was versioned. An int, as
# load_own_state() expects for state saved before it was versioned.
UNVERSIONED_REGISTRY_VERSION = 1


class PeerRegistryEntryV1(BaseModel):
    state: PeerState
    public_encryption_bundle: Optional[dict] = None


class PeerRegistryEntryV2(PeerRegistryEntryV1):
    # The id of the peer's SyftBox, recorded at peering.
    syftbox_id: Optional[str] = None


class PeerRegistryV1(MigratableObject, registry=own_state_registry):
    """The state of each peer, and the key bundle it published."""

    canonical_name: str = PEER_REGISTRY_CANONICAL_NAME
    version: str = "1"

    # peer email -> entry
    peers: dict[str, PeerRegistryEntryV1] = Field(default_factory=dict)


class PeerRegistryV2(PeerRegistryV1):
    """V2 adds the id of each peer's SyftBox."""

    version: str = "2"

    # peer email -> entry
    peers: dict[str, PeerRegistryEntryV2] = Field(default_factory=dict)


@own_state_registry.migration(PEER_REGISTRY_CANONICAL_NAME, "1", "2")
def _peer_registry_v1_to_v2(registry: PeerRegistryV1) -> PeerRegistryV2:
    # A V1 entry has no SyftBox id: None.
    return PeerRegistryV2.model_validate(
        registry.model_dump(exclude={"canonical_name", "version"})
    )


# Current-version aliases: callers always work with the latest PeerRegistry.
PeerRegistry = PeerRegistryV2
PeerRegistryEntry = PeerRegistryEntryV2


def load_peer_registry(data: bytes) -> PeerRegistry:
    """Load SYFT_peers.json and migrate it to the latest version.

    Raises:
        ValueError: when the file is not a PeerRegistry this client reads, such
            as one a later client saved.
    """
    fields = json.loads(data)
    if "canonical_name" not in fields:
        data = _unversioned_registry_as_v1(fields)
    return load_own_state(data, PEER_REGISTRY_CANONICAL_NAME)


def _unversioned_registry_as_v1(peers_file_fields: dict) -> bytes:
    """A file of syft 0.10.2, as the fields of a PeerRegistryV1."""
    entry_by_peer = {
        email: entry
        for email, entry in peers_file_fields.items()
        if email != PEERS_META_KEY
    }
    v1_fields = {"version": UNVERSIONED_REGISTRY_VERSION, "peers": entry_by_peer}
    return json.dumps(v1_fields).encode()

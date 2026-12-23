import json
from typing import Any

from syft_migration import (
    MigratableObject,
    MigrationError,
    MigrationRegistry,
    MigrationService,
)

from syft.version import SYFT_VERSION

PACKAGE_NAME = "syft"

# Hardcoded, language-agnostic identifier for the syft protocol. A peer reads it
# as a key in SYFT_version.json, so it changes only with the released artifacts
# that carry it (history/).
PROTOCOL_NAME = "syft"

# Incrementing version of the syft protocol.
SYFT_CLIENT_PROTOCOL_VERSION = "1"

# Oldest syft protocol this release still reads. "0" refuses no peer.
# Raise it only when the code drops support for a released protocol, because a
# peer below the floor cannot exchange syft messages with this release.
MIN_SUPPORTED_SYFT_CLIENT_PROTOCOL_VERSION = "0"

# Package-local registry for all versioned syft objects. The current
# protocol schema is computed from the objects registered into it.
client_registry = MigrationRegistry(
    protocol_name=PROTOCOL_NAME,
    package_name=PACKAGE_NAME,
    package_version=SYFT_VERSION,
    protocol_version=SYFT_CLIENT_PROTOCOL_VERSION,
    min_supported_protocol_version=MIN_SUPPORTED_SYFT_CLIENT_PROTOCOL_VERSION,
)

# Shared service for loading/migrating syft objects.
client_migration_service = MigrationService(registry=client_registry)


def get_versioned_class(data: dict, canonical_name: str) -> type[MigratableObject]:
    """The class of the ``canonical_name`` version that ``data`` names.

    Raises:
        MigrationError: when ``data`` is not a ``canonical_name`` of a version this
            release knows, such as a file written by an unsupported syft release.
    """
    found = data.get("canonical_name")
    if found != canonical_name:
        raise MigrationError(
            f"Expected a {canonical_name}, found "
            f"{found if found else 'data without identity fields'}"
        )
    return client_registry.get_class(canonical_name, data.get("version"))


def load_current(data: dict, canonical_name: str) -> MigratableObject:
    """Load ``data`` as a ``canonical_name`` and migrate it to the latest version.

    Raises:
        MigrationError: when ``data`` is not a ``canonical_name`` of a version this
            release knows, such as a file written by an unsupported syft release.
    """
    obj = get_versioned_class(data, canonical_name).model_validate(data)
    return client_migration_service.migrate(
        obj, client_registry.latest_version(canonical_name)
    )


# State that only the client that saved it reads back, such as a checkpoint. No
# peer reads it, so this registry is not advertised to peers and holds no
# downgrades.
OWN_STATE_PROTOCOL_NAME = "syft-own-state"
# Never released or compared with a peer's.
OWN_STATE_PROTOCOL_VERSION = "0"

own_state_registry = MigrationRegistry(
    protocol_name=OWN_STATE_PROTOCOL_NAME,
    package_name=PACKAGE_NAME,
    package_version=SYFT_VERSION,
    protocol_version=OWN_STATE_PROTOCOL_VERSION,
)
own_state_migration_service = MigrationService(registry=own_state_registry)


def load_own_state(
    data: bytes, canonical_name: str, context: dict[str, Any] | None = None
) -> MigratableObject:
    """Load the JSON ``data`` as a ``canonical_name`` and migrate it to the
    latest version. JSON saved before the object was versioned loads too.
    ``context`` is the pydantic validation context, such as a checkpoint state folder.

    Raises:
        ValueError: when ``data`` is not a ``canonical_name``, or has a version
            this client does not know, such as one a later client saved.
    """
    fields = json.loads(data)
    if not isinstance(fields, dict) or "version" not in fields:
        raise ValueError(f"The data is not a saved {canonical_name}.")
    if "canonical_name" not in fields:
        # Saved before it was versioned: no name, and an int version.
        fields |= {"canonical_name": canonical_name, "version": str(fields["version"])}
        data = json.dumps(fields).encode()
    if fields["canonical_name"] != canonical_name:
        raise ValueError(
            f"Expected a {canonical_name}, found {fields['canonical_name']}."
        )
    _raise_for_unknown_own_state_version(canonical_name, fields["version"])
    saved_class = own_state_registry.get_class(canonical_name, fields["version"])
    # From the JSON, not a dict: only JSON validation decodes base64 bytes.
    saved_state = saved_class.model_validate_json(data, context=context)
    return own_state_migration_service.migrate(
        saved_state, own_state_registry.latest_version(canonical_name)
    )


def _raise_for_unknown_own_state_version(canonical_name: str, version: str) -> None:
    """Refuse a ``version`` of ``canonical_name`` that this client has no class
    for. A later client can change what a field holds while the object still
    parses, so reading it would restore the wrong state without an error."""
    known_versions = own_state_registry.versions(canonical_name)
    if version not in known_versions:
        raise ValueError(
            f"This {canonical_name} has version {version}, and this client reads "
            f"versions {', '.join(known_versions)}."
        )

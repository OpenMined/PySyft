"""Syft's naming rules for stored files and documents.

These rules belong to syft, not to any backend: a backend stores names, and the
sync layer gives them meaning. They move here from the Drive transport one at a
time.
"""

EVENTS_MESSAGE_PREFIX = "syfteventsmessagev3_"
PROPOSALS_MESSAGE_PREFIX = "msgv2_"

# syft 0.10.2 writes the version of SYFT_peers.json under this reserved key. Each
# entry now carries its own version (PeerRegistryEntry), so a reader skips the
# key, and it never appears as a peer.
PEERS_META_KEY = "_meta"


def is_message_file_name(name: str) -> bool:
    """Whether ``name`` is the name of an events or a proposals message file."""
    return name.startswith((EVENTS_MESSAGE_PREFIX, PROPOSALS_MESSAGE_PREFIX))


def timestamp_from_message_name(name: str) -> float | None:
    """The send time a message file carries in its name, or None.

    Both message formats put the time second: ``syfteventsmessagev3_<ts>_<id>``
    for events and ``msgv2_<ts>_<id>`` for proposals.
    """
    if not is_message_file_name(name):
        return None
    parts = name.split("_")
    if len(parts) < 2:
        return None
    try:
        return float(parts[1])
    except ValueError:
        return None

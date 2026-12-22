# Peer request flow

1. **DS requests access**: `ds_manager.add_peer(do_email)` - Creates a peer request stored in transport layer
2. **DO loads requests**: `do_manager.load_peers()` - Populates `_peer_requests` list
3. **DO approves**: `do_manager.approve_peer_request(ds_email)` - Moves peer from `_peer_requests` to `_approved_peers`
4. **Sync enabled**: Only approved peers can sync files. Unapproved peer messages are ignored.

The DS sends nothing until it has read the DO's policy from the DO's `SYFT_version.json`. Each side
finds the other's folders, `SYFT_version.json` and key bundle in Drive's changes feed first. The
feed shows a new share within seconds, while Drive's search took 1-2 minutes on a Workspace account.
Search stays the fallback, for files shared before the client started.

Peer states: `ACCEPTED`, `REQUESTED_BY_ME`, `REQUESTED_BY_PEER`, `REJECTED`

## When a peer deletes its SyftBox

Every SyftBox publishes a random `syftbox_id` in its `SYFT_version.json`, in version 1 of
`PeerInfo`. syft 0.10.2 cannot read that version, so a peer on 0.10.2 refuses a peer on this release
until it upgrades. Each login keeps the id it finds there, and a SyftBox whose file has none gets a
new one, so `delete_syftbox` gives the next SyftBox a new id. An earlier release rewrites the file
without the id, so every client of one account must run the same release. Each client records the id
of each peer in `SYFT_peers.json` at peering, or the first time it sees one. That file is a versioned
`PeerRegistry`, and version 2 adds the id of each peer. A file that syft 0.10.2 saved has no
version, and loads as version 1. syft 0.10.2 cannot read version 2.

`load_peers()` removes an accepted peer when its channels to me are gone, or when it publishes
another SyftBox id than the recorded one. Both sides then start from scratch:

- The client deletes the inbox and outbox folders it made for the peer, and the peer's entry in
  `SYFT_peers.json`.
- A DS deletes the files it received from the peer, with the results of its jobs, and the state it
  saved of the peer, locally and on its Drive. A DO forgets what it sent the peer, so it sends
  everything again once the peer is approved again.
- The client prints a warning. To connect again, the user runs `add_peer`, which also trusts the
  peer's new key.

When a DO approves the old request of a DS with a new SyftBox, the DS sees the new id and removes
the DO. The DO then sees that the channels of the DS are gone and removes the DS, so both peer
again. Drive moves the peer's messages in a deleted outbox to the root of the peer's My Drive, where
the peer's next `delete_syftbox` deletes them.

Only the process that removes the peer deletes its local data. Another machine of the same DS
keeps its copy.

The enclave mode turns all of this off: there an enclave starts a new SyftBox at each boot, and its
key is trusted through attestation.

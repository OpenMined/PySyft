# Login flow

A login builds a client in three layers. The code is in `syft/sync/login.py` and
`syft/sync/login_flow.py`. The logins of syft-rds and syft-enclave use the same layers.

1. **API**: `login_do()`, `login_ds()` and `login()`. They pass their arguments to layer 2, and
   the result of layer 2 to layer 3. On Colab, a Google Drive login with no email first gets the
   email of the Google account of the notebook.
2. **Prepare**: `prepare_login_config()` checks the arguments and returns a frozen
   `LoginConfig`: the config of the client, the key file, and the `sync` and `load_peers` flags.
   It reads only the settings and the environment. It calls no service, uses no file, starts no
   thread and asks the user nothing.
3. **Start**: `build_and_start_client(login_config, wrap_engine)` does these steps, in this
   order:
   1. Sign in to each transport of the client, the peering one first. Google Drive checks that
      the token is the account of the email. Firebase asks for an emailed link, unless this
      machine has a session.
   2. Check the version files on the transport of the peering. Only Google Drive has a version
      check. It can prompt the user, and delete the state.
   3. Copy the key file into the syftbox.
   4. Build the sync engine. This loads the local state, and calls no service. One exception:
      on Colab, the Drive service gets its credentials from the Google login of the notebook.
   5. Build the client that the login returns around the engine, with `wrap_engine`.
   6. Start the connections. Google Drive takes the bookmark of its changes feed. It finds the
      personal SyftBox folder, creates it, or renames the folder of an earlier client version.
      It raises on a folder of a later version. WebRTC starts the aiortc loop.
   7. Publish the own peer info, then sync and load the peers, as the login asks.

The version check can delete the local state, and the key import replaces the keys. Therefore both
run before the build, which loads that state. The client is complete before the first sync, so
that its handlers see the synced files.

## Transports

Each `ConnectionConfig` names the classes of its transport, such as Google Drive or WebRTC:

- `login_class`: a `TransportLogin`, with `sign_in()` and `handle_version_mismatches()`.
- `transport_class`: a `Transport`, which builds a connection for each job of the router.
- `transport_name`, `persists_owner_state` and `carries_collections`: what the transport supports.

A new transport adds a config, a login class and a transport class in its own package.
`build_and_start_client()` and `SyftboxManager._connections_from_config()` do not change.
Layers 1 and 2 do: a new mode needs a flag in each login and in `prepare_login_config()`, a
member of `TransportMode`, and a branch in `_resolve_router_config()`.

## A client built outside a login

Code that builds a client with `from_config()` must then start its connections:
`SyftboxManager.start_connections()`, through `sync_engine` for a `SyftRDSClient`, or
`SyftEnclaveClient.start_connections()`. Without that call, a Google Drive client raises
`RuntimeError` at its first load of peers, because its changes feed has no bookmark. The p2p
connection of a WebRTC client stays closed, and raises `ConnectionError` at its first load of
peers.

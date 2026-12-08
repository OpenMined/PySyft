# Versions and migrations

Syft versions two kinds of state, for different reasons.

## Own state

Own state is read back only by the client that saved it, such as a checkpoint. After a user
upgrades syft, the new release reads what the old release saved. So each object of own state has a
version, and a newer release upgrades an older version to its own.

An older release does not have to read what a newer release saved, so own state needs upgrade
migrations only, no downgrades. When it does find a version newer than any it knows, for example
after a user went back to an older syft, it raises an error instead of guessing what the fields
mean.

Once a release publishes a version of an object, that version must never change, not even by a
field with a default. Its class is how every later release reads the files users saved with it. To
change the object, add a new version with an upgrade migration. Until a release publishes a
version, it may still change.

Each package keeps an example file for every version of its objects: `syft` in
`tests/migrations/unit/fixtures/<canonical_name>/v<version>.json`, and `syft-job` and
`syft-datasets` in `packages/<package>/tests/migrations/unit/fixtures/<canonical_name>/v<version>.yaml`.
A test in each package loads every example file and upgrades it to the latest version. In `syft`,
`test_own_state_fixtures.py` also fails when the class of a version no longer reads its example
file back exactly.

## Peer-to-peer state

Peer-to-peer state is read by a peer: a DO on one release and a DS on another read each other's
files on Drive. So each object sent to a peer has a version, and the two clients turn it into a
version that both of them read.

Each package, `syft`, `syft-job` and `syft-datasets`, has a protocol version for what peers read:
one number for the set of object versions a release reads and writes. A client publishes the
protocol version of each package in its version file on Drive (`SYFT_version.json`), together with
the schema of each object (the list of its fields and their types). That way a peer knows which
versions this client reads.

When two peers speak different protocol versions, they agree on the lower one. The client on the
higher version does all the conversion: it downgrades what it sends to the agreed version, and
upgrades what it receives to its own. Internally it always works with its own latest version. The
client on the lower version does nothing special: it reads and writes its own version, because that
is the one they agreed on. So an old release never needs to know about the versions that came after
it.

Two cases fall outside this. Each release has a lowest protocol version it still supports. When a
peer's version is below it, the two cannot agree, and the client raises an error. And when a client
has not read a peer's version file yet, it cannot agree on a version with that peer. Depending on
the call, it then raises an error, or it assumes the peer speaks its own protocol version and logs
a warning.

Peer-to-peer state needs migrations both ways, because the client on the higher version upgrades
what it receives and downgrades what it sends. The code in dev must always work with the latest
release, so a p2p versioned object that a release published must never change. To change it, add a
new object version, which also means a new protocol version. Sometimes we choose not to, because
nobody uses the latest release, or because we want a breaking release: one that does not work with
the releases before it. The steps to add a version are in
`packages/syft-migration/docs/object-versions.md`.

Tests fail when a step was forgotten: a versioned class that is not in its registry
(`test_objects_registered.py`), or a version without a migration path to every other version
(`test_upgrade_paths.py`).

## One entrypoint per kind of state

Ideally every object is read and written through a single entrypoint, such as `load_current()` for
what peers read. Then every file goes through the same migrations, and a test of that entrypoint
tests every migration.

Sometimes the scaffolding is not there yet, and an object temporarily needs its own entrypoint, with
custom code around the migrations. For example, `load_own_state()` also reads checkpoints and
rolling states saved before they were versioned, which have no `canonical_name` and an `int`
version. Remove such code once the object versions that need it are deprecated.

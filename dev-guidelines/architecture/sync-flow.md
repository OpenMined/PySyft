# Sync flow

Every change travels as a message through folders on Google Drive. A DS writes proposed changes to
the DO's inbox. The DO writes the accepted changes, and its own changes, to one outbox per DS.

## DS: proposing a change

A DS changes a file in a DO's datasite by proposing the change. `DatasiteWatcherSyncer.on_file_change()`
queues the path, and `DatasiteWatcherSyncer.process_file_changes_queue()` sends one
`ProposedFileChangesMessage` to each DO. Each change carries the hash of the file that the DS last
saw. This happens straight away, not in `sync()`. `SyftboxManager.push_job_files()` uses it to
submit a job.

## One sync pass

`SyftboxManager.sync()` runs one pass. It takes a file lock (`<syftbox>/.sync.lock`), so two
processes do not sync the same syftbox at once, and loads the peers. Then it runs the DO part when
the manager has the DO role, and the DS part when it has the DS role.

### DO part

`DatasiteOwnerSyncer.sync()` handles the approved peers whose version is compatible. It runs these
steps in order:

1. **Restore state.** On the first pass, the DO restores its own state from Drive (checkpoints,
   rolling state and the newer events) and its collections.
2. **Record local changes.** The DO hashes its local files and compares them with the cached hashes.
   Each difference becomes a `FileChangeEvent`. This runs before the proposals, so that a proposal
   based on an older version of a file the DO changed is refused as outdated.
3. **Pull proposals.** For each peer, the DO reads the proposals in its inbox. It keeps only changes
   to syncable paths that the sender may write. When the hash in a change differs from the DO's
   current hash, the whole proposal is refused as outdated. Every proposal is archived afterwards,
   applied or not, so a bad one does not hold back the next.
4. **Save the owner state.** The DO writes the new events to its event log on Drive, and updates its
   rolling state. The DO reads these back only to restore its datasite, for example on a new
   machine.
5. **Deliver.** `DeliveryTracker` keeps a view of the files each peer holds. For each peer, the DO
   plans to send the files the peer may read but lacks, and to delete the files it may no longer
   have. The plan goes out as `FileChangeEventsMessage`s in that peer's outbox. A failed send is
   tried again, up to 3 times in one pass. A peer that is not ready gets nothing in this pass.

After the pass, the DO compacts an outbox that holds 20 or more message files, and creates a
checkpoint once 50 or more events have built up.

### DS part

`DatasiteWatcherSyncer.sync_down()` reads each DO's outbox, starting after the last message it
received, plus any message that landed late. It applies only events under that DO's own folder,
`<syftbox>/<do_email>/`, and drops the rest. After it applies the messages, and saves its state
when it saves one, it archives them, as the DO does with its inbox. The DS keeps its own state,
so the outbox holds only the messages it has not read yet. Then it downloads the shared
collections, such as datasets, in parallel.

The checkpoint state of each DO is a checkpoint and a rolling state. The DS saves both on its
Drive and in a local copy, `<syftbox>/.cache/watcher_checkpoint_state/<do_email>/`, unless
`persist_watcher_state` is off. When it starts, it restores them from Drive, which keeps them
through a Colab runtime reset, and makes the local copy match. It uses the local copy when Drive
has no checkpoint state for that DO, or cannot be reached. When Drive cannot be reached and a DO
has no local copy that can be read, the start raises: a DO started with no checkpoint state would
overwrite its checkpoint state on Drive at the next save.

The DS keeps the content of the files on disk, not in memory. The local copy of a DO holds
`checkpoint.json` and `rolling_state.json`, which hold no file content, and a `content/` folder with
one file per content, named by an id. In memory, a `StoredCheckpointFile` or a `StoredFileChangeEvent`
holds only that id, and reads its file when the content is used. On Drive, the checkpoint and the
rolling state are each a `.tar.gz` of the JSON and its content files, written to a temporary file
and uploaded from it in chunks. When the DS requires encryption, it encrypts that file with its own
key into a second temporary file, one segment at a time, and decrypts a download the same way, so
no archive is in memory as a whole. When a sync pass reads an outbox, the DS downloads each message to
a file in `<syftbox>/.cache/watcher_messages/<do_email>/`, reads one message at a time into memory,
and deletes the folder at the end of the pass. It writes the content of each change in the message
straight to the `content/` folder of the DO's local copy, and its events hold none of it.

## Events and messages

The DO stores all its state as `FileChangeEvent` objects, in `FileChangeEventsMessage` batches.
Each event contains:

- `id`: UUID for the change
- `path_in_datasite`: file path relative to the datasite
- `datasite_email`: the datasite the file belongs to
- `content`: file content, text or binary
- `old_hash`/`new_hash`: for change detection and conflict resolution. `new_hash` is None for a
  deletion.
- `is_deleted`: flag for deletion events
- `submitted_timestamp`/`timestamp`: when the change was submitted, and when the event was created

An events message is a `.tar.gz` file named `syfteventsmessagev3_{timestamp}_{uuid}.tar.gz`. A
proposal file name starts with `msgv2`. Before a message is sent to a peer, it is converted to the
protocol version the peer speaks, and encrypted when the pair uses encryption. A peer whose version
file is not read yet gets no message, because its protocol is not known.

The layout of an events message follows from its object version. A `FileChangeEventsMessageV1` holds
`message.json`, the message without the content of its events, and a `content/<event id>` file for
each change, the same layout as the local copy of the DS. A `FileChangeEventsMessageV0`, which a
peer on protocol 0 gets, holds one JSON with the content of each event inside it, binary content in
base64. The JSON names the version, so a client knows how to read the rest.

## Finding folders and files on Drive

Every Drive connection looks a folder or file up through `DriveCachedClient`, which keeps the
metadata of what it found, created or saw in Drive's changes feed in one `DriveCache`. A lookup by
name asks the cache first and searches Drive only when the cache has no match. A listing, such as
the datasets peers shared, always asks Drive. Each `sync()` reads the changes feed into the cache,
so a file a peer just shared is found within seconds, and a deleted one is dropped. Message files
stay out of the cache: they are found by listing their folder.

# Client API Reference

The client described here is `syft_rds.SyftRDSClient` (package `syft-rds`), which composes datasets and jobs on top of the `syft` sync engine:

```bash
pip install "syft>=0.10.0" "syft-rds>=0.6.0"
```

```python
from syft_rds import login_do, login_ds
```

`syft.login_do` / `syft.login_ds` also exist, but they return the bare sync engine (peers and file sync only) — no `datasets`, `jobs`, `create_dataset` or `submit_python_job`.

## Creating a Client

### `login_do(email, token_path=None)`

Create a Data Owner client.

```python
# Google Colab
do_client = login_do(email="owner@example.com")

# Jupyter Lab (local)
do_client = login_do(email="owner@example.com", token_path="path/to/token.json")
```

### `login_ds(email, token_path=None)`

Create a Data Scientist client.

```python
# Google Colab
ds_client = login_ds(email="scientist@example.com")

# Jupyter Lab (local)
ds_client = login_ds(email="scientist@example.com", token_path="path/to/token.json")
```

### Transport modes

`login_do` and `login_ds` take one transport mode. Pass True to at most one
of these flags. With none, the client uses `drive_only`.

| Flag                | Messages     | Peering      | Stores and datasets                                        | Logins                    |
| ------------------- | ------------ | ------------ | ---------------------------------------------------------- | ------------------------- |
| `drive_only`        | Google Drive | Google Drive | Google Drive                                               | Google Drive              |
| `webrtc_only`       | WebRTC       | Firebase     | Local disk, with no owner state. Datasets do not work yet. | Firebase                  |
| `webrtc_with_drive` | WebRTC       | Firebase     | Google Drive                                               | Google Drive and Firebase |

```python
# WebRTC only, with no Google Drive
do_client = login_do(email="owner@example.com", webrtc_only=True)

# WebRTC for messages, Google Drive for the stores and the datasets
do_client = login_do(
    email="owner@example.com",
    token_path="path/to/token.json",
    webrtc_with_drive=True,
)
```

The two WebRTC modes use OpenMined's Firebase project. To use another project,
set `SYFT_FIREBASE_PROJECT_ID` and `SYFT_FIREBASE_API_KEY`. The first login on a
machine sends a sign-in link to the email; paste the link into the notebook.
`infra/firebase/README.md` explains how to set up a project.

In the two WebRTC modes, peers connect directly, with a public STUN server.
`use_webrtc_turn_relay=True` lets them connect through the TURN relay of the
project when no direct path works. The relay is off by default, so that no
client uses it by accident. Of two peers, the one whose email sorts first
starts the connection, and only its flag counts. So both peers should pass it.

In the two WebRTC modes, a message to a peer waits in a queue on local disk
until both peers are online. So these modes need a disk that persists. When the
disk is lost, as at each Colab runtime reset, the waiting messages are lost too.
A `webrtc_with_drive` DO then sends each peer every file it may read again.

syft-bg works only with `drive_only`. Its services log in over Google Drive, so
they see neither the peers nor the messages of a WebRTC mode.

---

## Properties

### `client.email`

The email address of the client.

### `client.peers`

Get the list of peers. Auto-syncs before returning.

- **DO**: Returns approved peers followed by pending peer requests.
- **DS**: Returns all connected peers.

Returns a `PeerList`.

### `client.jobs`

Get the list of jobs. Auto-syncs before returning.

Returns a `JobsList`. Address a job by **email, then name** — a job name is
unique per datasite and submitter, so the email is what makes the name resolve
to one job, and both parts stay the same as jobs are added:

```python
# as the data scientist, naming the data owner
client.jobs["do@org.com"]["analysis"].output_paths

# as the data owner, naming the submitter
client.jobs["ds@org.com"]["analysis"].approve()
```

**A single email keeps the jobs it is a party to**, on either side: the datasite they
sit on, or the person who submitted them. Usually that is the other party — a
data scientist names the data owner, a data owner names the submitter — but
naming yourself works and keeps your own, which is what a `PermissionError` on
someone else's job suggests. Job names cannot contain `@`, so the two kinds of
key never collide.

Two emails select the jobs on one datasite from one submitter. Give the email
of the datasite owner first and the email of the submitter second:

```python
client.jobs["do@org.com"]["ds@org.com"]["analysis"].approve()
```

Use two emails when one email and a name select more than one job:

- One submitter sent jobs with the same name to two datasites.
- Two people each sent the other a job with the same name.

A bare name (`client.jobs["analysis"]`) searches every datasite at once. It
still works, but it raises when more than one job answers to it, and the message
names whichever key separates them.

A job name can no longer hold an `@`. A job submitted before that rule still
resolves by name, with a `DeprecationWarning`; the next version will not resolve
it, so rename such a job.

Positional indexing (`client.jobs[0]`) also works and matches the Index column
in the table, but positions shift as jobs are added, so prefer an email and a
name. A position is worth using in one case: two jobs that share a datasite, a
submitter and a name, which no email separates.

### `client.datasets`

Get the dataset manager. Auto-syncs before returning.

Returns a `SyftDatasetManager`. Use `.get_all()` or `.get(name, datasite)` to query datasets.

---

## Peer Management

### `client.add_peer(peer_email)`

Request a peer connection.

- **DS** calls this to request access to a DO.
- The DO must approve the request before syncing is enabled.

```python
ds_client.add_peer("owner@example.com")
```

### `client.load_peers()`

Reload the peer list from the transport layer.

### `client.approve_peer_request(email_or_peer)`

Approve a pending peer request. **DO only.**

```python
do_client.approve_peer_request("scientist@example.com")
```

### `client.reject_peer_request(email_or_peer)`

Reject a pending peer request. **DO only.**

```python
do_client.reject_peer_request("scientist@example.com")
```

---

## Syncing

### `client.sync(auto_checkpoint=True, checkpoint_threshold=50)`

Sync local state with the peers: over Google Drive, or over WebRTC in the
WebRTC modes.

- **DO**: Pulls incoming messages from approved peers and optionally creates a checkpoint.
- **DS**: Pushes pending changes and pulls results from peers.

In the WebRTC modes, a sync also opens a channel to each approved peer that has
none. A channel opens in the background, so a message that waits for this
client can arrive at a later sync. A failure in the background, such as a
failed connect to one peer, is logged as an error and does not stop the sync.

```python
client.sync()
```

### `client.close()`

Close the channels to peers and the listen on the Firebase project, in the
WebRTC modes. A Drive client keeps nothing open. A second login of the same
email in one process closes the earlier client by itself, as when a notebook
runs a login cell again.

---

## Datasets

### `client.create_dataset(name, mock_path, private_path=None, summary=None, users=None, upload_private=False)`

Create and upload a dataset. **DO only.**

- `mock_path`: Path to public mock data (shared with approved peers).
- `private_path`: Path to private data (never leaves the DO).
- `users`: List of emails to share with, or `"any"` for all approved peers.

```python
do_client.create_dataset(
    name="my dataset",
    mock_path="/path/to/mock.csv",
    private_path="/path/to/private.csv",
    summary="Example dataset",
    users=["scientist@example.com"],
)
```

### `client.delete_dataset(name, datasite)`

Delete a dataset. **DO only.**

```python
do_client.delete_dataset(name="my dataset", datasite="owner@example.com")
```

### `client.share_dataset(tag, users)`

Share an existing dataset with additional users. **DO only.**

- `tag`: Dataset name.
- `users`: List of email addresses or `"any"`.

```python
do_client.share_dataset("my dataset", users=["new_user@example.com"])
```

---

## Jobs

### `client.submit_python_job(user, code_path, job_name=None, entrypoint=None, share_logs_with_submitter=False, share_outputs_with_submitter=None, share_files=None)`

Submit a Python job to a Data Owner. **DS only.**

- `user`: DO email to submit the job to.
- `code_path`: Path to a Python script or folder.
- `entrypoint`: Entry script (auto-detected if `main.py` exists in folder).
- `share_logs_with_submitter`: Ask to read stdout and stderr.
- `share_outputs_with_submitter`: Ask to read the outputs. `None` asks for them
  unless `share_files` is given.
- `share_files`: Instead of the two flags, who should read which file, as
  `{file: [emails]}`. The DO approves all of the request, part of it, or none.
  Each file goes only to the readers listed for it, so name yourself too for
  each file you want to read.

```python
ds_client.submit_python_job(
    user="owner@example.com",
    code_path="/path/to/script.py",
    job_name="analysis",
)
```

### `client.submit_bash_job(user, script, job_name="")`

Submit a bash job to a Data Owner. **DS only.**

- `user`: DO email to submit the job to.
- `script`: Bash script content to execute, not a path to a script.

```python
ds_client.submit_bash_job(
    user="owner@example.com",
    script="echo hello",
)
```

### `client.process_approved_jobs(stream_output=True, timeout=None, force_execution=False, share_logs_with_submitter=False, share_outputs_with_submitter=False, ignore_peer_version=False)`

Run all approved jobs. **DO only.**

- `stream_output`: Stream stdout/stderr in real-time.
- `timeout`: Timeout in seconds per job (default: 300).
- `force_execution`: Skip version compatibility checks.
- `ignore_peer_version`: Run jobs from peers whose version is incompatible.
- `share_logs_with_submitter`, `share_outputs_with_submitter`: Approve the logs or
  the outputs for the submitter, on top of the job's approval. They are written to
  the job's approved read permissions before it runs; after the run, the runner
  shares only what those approve. An api call ignores both: its api and output
  policy decide.

```python
do_client.process_approved_jobs()
```

A job whose submitter runs an incompatible version is not run. Each one is
reported by name, with the submitter and the reason:

```
⏭️  1 approved job(s) did not run:
   • analysis (submitted by ds@example.com): Skipping peer ds@example.com: incompatible version.
   Pass ignore_peer_version=True to run them anyway.
```

The job stays at `approved`, so it runs on the next call once the versions match.

### `client.run_job(job, share_outputs_with_submitter=False, sync=False)`

Run one approved job. **DO only.** Takes the same options as `process_approved_jobs`.
Raises if the submitter runs an incompatible version. Pass `sync=True` to sync after.

```python
job = do_client.jobs["analysis"]
do_client.run_job(job)
```

### `client.share_job_results(job, share_logs_with_submitter=False, share_outputs_with_submitter=False, share_files=None, sync=False)`

Share more of a finished job's files. **DO only.** Adds the readers to the job's
approved read permissions and grants them read at once. A read already given is
not taken back. Also works on an api call whose output policy held the outputs back.

- `share_files`: Who may read which file, as `{file: [emails]}`.

```python
do_client.share_job_results(job, share_outputs_with_submitter=True, sync=True)
```

---

## Cleanup

### `client.delete_syftbox(verbose=True, broadcast_delete_events=True)`

Delete all SyftBox state: Google Drive files, the peer list in Firebase in the
WebRTC modes, local caches, and local folder. In the WebRTC modes, the client
then closes its channels to peers. Log in again to use the email.

- `broadcast_delete_events`: Notify approved peers about deleted files before cleanup.
  In the WebRTC modes, the reset waits up to 30 s for the peers to confirm the
  delete events, then names the peers that did not. Those peers keep the files.

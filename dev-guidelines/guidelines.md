# Development guidelines

These guidelines apply to all code in this repo. How we write about the code is in `language.md`.
Claude Code reads this file through `CLAUDE.md`. Every PR description rates the PR against the
high-level, mid-level and low-level sections below, and so does the `syft-pr-review` skill.

## High level

These guidelines cover choices that take a lot of work to change later. Which part of the code owns
a responsibility is such a choice. Which file holds the code is not, because moving code to another
file is easy.

- **The right classes and functions.** Reuse an existing class when its responsibility fits. When
  adding a class, explain why the existing classes do not fit. Give each class a single domain
  responsibility: for example, do not combine job approval state and transport configuration in
  one class. Remove an abstraction that adds no behavior or useful separation, such as a base
  class with one subclass when the base class has no independent purpose. Fix a repeated problem
  in the code that produces the copies, not in each copy. For example, if notebook wrappers
  repeatedly need the same sections, use a shared template with those sections pre-filled rather
  than repairing each generated wrapper. Do not introduce a shared abstraction for cases that do
  not yet exist.
- **The right place.** Put code where the responsibility is owned: per-peer setup where peers
  load, a role-specific step in that role's code, and permission edits in `syft-perms`. Do work
  that only has to happen once at the event that creates the need for it, such as peering or
  sign-in. Do not put a readiness check for that work in code that runs again and
  again, such as `load_peers()`, which runs at every `sync()`.
- **PR size.** Describe the purpose of a PR in one sentence. A large PR is not automatically a
  problem, but all changes in the PR must serve the same purpose.
- **Justified complexity.** When a feature adds substantial complexity, such as logic across many
  code paths, explain why the feature needs that complexity.

## Mid level

### User-facing code

- Make common user actions easy without preventing less common actions. A user should be able to
  discover the common case through autocomplete and the docstring without consulting the docs.
  For example, `client.submit_python_job()` has a boolean `share_outputs_with_submitter` for
  sharing outputs with the submitter, and a dict `share_files` for sharing files with other
  parties. Raise when `share_files` is supplied together with a true `share_outputs_with_submitter`
  or `share_logs_with_submitter` flag. After a run, `job.share_logs()` and `job.share_outputs()`
  cover the common shares, and `job.share()` shares any file.
- Users sometimes work directly with syftbox files and folders, so their layout and contents are
  part of the user experience as well as storage. Keep user-visible stored formats simple.
- Let users pass plain values, such as file names and email addresses, not objects of internal
  classes, so that a user does not have to learn how to build those objects. For example,
  `share_files` maps each file to the email addresses that may read it:
  `{"stdout.txt": ["ds@example.org"]}`.
- Let users identify an object by stable identifiers, such as email and name, rather than by its
  position in a list.
- A warning or error names the attempted action, the affected object and the reason. When the
  system repairs state automatically, report what state was repaired.
- When you add an argument to a user-facing function, describe the argument in both the docstring
  of the function and the user docs, such as `docs/API.md`.

### Function and method structure

- For functions, put the logic to decide for an optional action in the caller, not in the function
  that performs the action. When the action function must make that decision itself, prefix its name
  with `maybe_`, as in `maybe_do_x()`.

  A similar pattern is also advised against: when a function bundles both a condition to return
  something plus an optional return object, move the condition into the caller. Do not return `None`
  to tell the caller to skip a step. Write a function that answers the yes/no question, and let the
  caller check that function's answer:

  ```python
  # not this
  note = job._log_note(log_file)
  if note:
      text += note

  # but this
  if job.log_is_truncated(log_file):
      text += LOG_TRUNCATION_MESSAGE
  ```

- Aim for 20 lines per function or method. A reviewer flags a function or method over 40 lines,
  unless the function or method:

  - mostly makes calls to other functions,
  - mostly prints output,
  - renders output, or
  - sits at the edge of the codebase: the function is the lowest call in the stack trace, or
    the function is called only in one specific scenario.

  Test functions are exempt, because a long test is normal.

- Keep the cyclomatic complexity (the number of paths through a function) at 10 or below.
- Try to keep two kinds of function apart: a function that is mostly a list of calls to other
  functions, and a function that does the work of one concrete step. For example, a function in
  the connection router can be a list of calls:

  ```python
  recipients = get_recipients()
  encrypted_msg = encrypt(message)
  signed_and_encrypted_msg = sign(encrypted_msg)
  send(signed_and_encrypted_msg)
  ```

  A function for one step does the work itself, such as writing files and their permissions to a
  folder. When a function that lists calls needs to process the result of one call, keep that
  processing short, or move that processing into a helper. Ideally, helpers prepare data, and the
  function that lists the calls decides when to save and send the data.

- Give a function or method one responsibility. When a function performs two distinct
  responsibilities, split the function.

### Consistency

- When two functions do the same work, keep the work in one function and call that function from
  both places. A repeated line or two is fine.
- Keep each piece of state in one place. A cache may hold a copy. Keep the state of an object on
  that object, such as `Peer.state_at_start`, not in a separate dict keyed by the object's id.
- Handle two similar cases the same way, in one code path. For example, the DO once gave each
  outgoing message a `planned` flag: a failed planned message was dropped, and any other failed
  message went back on the queue. Now every message gets the same handling, and the flag is gone.
- When callers must provide a value, make the argument required instead of optional with a
  fallback. For example, `grant_peer_info_read()` requires `peer_info`: a fallback to the current
  version would write a peer info file without the encryption policy.
- When you rename a concept, change every use of the old name, including file names and docs, and
  keep no alias.
- Do not give a new name to something that already has one. When the code says `read_permissions`
  everywhere, do not call it `disclosures` now.
- Give each field, name or user-visible label one consistent meaning:
  - Do not change the meaning between cases. A job's "Approval" row says how the job was approved:
    manually or automatically. An enclave job should not use that row to identify "every data
    owner" as the approver.
  - Do not combine separate meanings in one field. A row saying "every data owner approved;
    nothing was requested" combines the job's approval status with which files were requested.

### Drive API calls

When we communicate over Google Drive (and maybe Microsoft 365 later), we want to:

1. make as few API calls as possible,
2. do as much as possible in parallel, and
3. make sure the system recovers from a failed API call or a closed notebook.

These goals keep the system fast, let us recover the state after a user signs back in, and mean
that we never lose data. Consider all three goals whenever you add a Drive API call. In practice:

- List a folder once, then download its files in parallel. Do not list the folder again for each
  file.
- Reuse the ids that `DriveCache` already holds, such as folder ids or a file's parent id, instead
  of fetching the ids again.
- Batch small files into one message, subject to the limit for that message type; for example, the
  DS's send queue puts pushed files into messages of up to `MAX_MESSAGE_SIZE`
  (`syft/sync/sync/send_queue.py`).
- Share a file with a read grant, not with a copy, and do not write the same data twice.
- When changing a code path that calls Drive, count the Drive API calls for that path before and
  after the change.

### Error handling

Raise errors by default. Do not return a bool or `None` to signal that an operation failed. A
function that answers a yes/no question, such as `log_is_truncated()`, returns a bool, but must not
turn an error into `False`.

- Some cases need something else. For example, when one failed item must not stop the work on the
  other items, such as a sync that sends to many peers, log the failed item with its error, skip it,
  and go on with the others. A failed send can be retried a few times, then logged and dropped.
  Reuse the DO's limit, `MAX_SEND_ATTEMPTS` in `syft/sync/sync/datasite_owner_syncer.py`, instead of
  adding another limit.
- Raise on invalid input from the caller. For data received from a peer, keep the valid part. For
  example, `validate_read_permissions()` raises on the caller's input, and
  `validate_read_permissions_as_do()` keeps the valid entries of the read permissions a DS wrote.

### State

When adding state, check whether the stored state needs a version so a syftbox can be restored
correctly. A cache does not need a version when starting with an empty cache is safe. When changing
a stored format, increase the format version and keep reading the old version.
`dev-guidelines/architecture/migrations.md` explains which state needs a version and how to add
one.

- Keep stored formats simple: store the content of a user's file as bytes rather than a union of
  content types, and store a path rather than another copy of a file. For example,
  `CheckpointFileV2.content` is bytes, with text saved as UTF-8.
- Normalize input, such as email addresses, once where syft reads the input: `lowercase_email()`
  runs in the validators of the models that syft loads, such as the checkpoint and rolling state
  models. After that, compare values exactly.

Define paths for folders that store state on disk in the config class of the object that saves the
state. Usually the path is a field with a default. When the path depends on other config fields,
such as `syftbox_folder`, use a property. Do not construct those paths in the code that creates an
object from the config. The config then provides one place to find where the state is saved.
For example, `DataSiteWatcherCacheConfig.message_download_folder` gives
`<syftbox>/.cache/watcher_messages/`.

### Tests

- Cover supported use cases and realistic failure cases. Write one test per behavior: do not add
  test cases that take the same code path as an existing test, and do not test scenarios that
  cannot happen. Security-related code needs good coverage.
- Write both a unit test and an integration test for a change when possible. Unit tests run in
  memory and are fast. Drive integration tests call Google Drive and are slow.
- A client from `pair_with_mock_drive_service_connection` must run the same code as a client on
  real Drive: do not turn a step off in mock mode, such as saving and restoring state, because then
  no unit test runs that step. Construct a test client from its config rather than patching the
  client after construction.
- When a method raises on a missing file or bad input, test that by calling the method directly,
  not by running a whole scenario that reaches it. For example,
  `test_approve_refuses_when_approval_file_missing` calls `EnclaveJobInfo.approve()` on a job in a
  temporary folder. It does not run an enclave job with two DOs, a DS and the enclave.
- When a setting changes which code runs, run the tests once for each value of the setting. For
  example, every protocol downgrade test runs once with encryption off and once with encryption on,
  through a parametrized `pair` fixture.
- A test name describes the behavior being tested without requiring a reader to open the test.
  A name of 5 or 6 words is fine. Drop articles and padding words:
  `test_no_hint_when_do_owns_no_jobs`, not
  `test_no_hint_when_the_do_owns_none_of_the_jobs`.
- Put tests for a component in a dedicated file, or in a dedicated folder when the component
  needs multiple test files.
- Drive integration tests call the real Drive API, so keep the number of calls low. One test may
  check several outcomes when all outcomes belong to a single flow.

Use the connection-specific pairing method to set up a pair of clients. Unit tests use
`SyftboxManager.pair_with_mock_drive_service_connection`:

```python
ds_manager, do_manager = SyftboxManager.pair_with_mock_drive_service_connection(
    use_in_memory_cache=True,  # or False for filesystem cache
    sync_automatically=False,  # Control sync timing in tests
)
```

Integration tests use `SyftboxManager._pair_with_google_drive_testing_connection`:

```python
ds_manager, do_manager = SyftboxManager._pair_with_google_drive_testing_connection(
    do_email=EMAIL_DO,
    ds_email=EMAIL_DS,
    do_token_path=token_path_do,
    ds_token_path=token_path_ds,
)
```

Integration tests need OAuth tokens in the `credentials/` folder, and the env vars
`AI_AUDIT_EMAIL_DO` and `AI_AUDIT_EMAIL_DS`. `CONTRIBUTING.md` explains how to create the tokens.

## Low level

### Naming

- Use established terms. Prefer a plain word to jargon, such as `SendQueue`, not `Spool`, and use
  the same term in the API, the helpers, the file names and the docs.
- A function or method name states the operation and its target: prefer
  `client.submit_python_job()` over `client.submit()`. A caller should know the operation and its
  target without opening the function. This matters even more with agentic coding, because we
  often no longer read every line. For example, `grant_review_folder_read()` is misleading if the
  function grants access to specific files rather than to the folder. A name that mentions only one
  of two operations is usually wrong unless the second operation is very small or part of the
  first. A user-facing API may sometimes use a shorter name when the target is clear from the API
  context. Mention new or changed user-facing APIs in the PR description.
- Variable names are precise, but brief. When a folder is the review folder, name it
  `review_folder`, not `folder`.
- A variable name identifies the value as well as its state. Do not use `missing`, `pending` or
  `new` alone; use names such as `missing_files`, `pending_paths` or `new_hash`.
- A class name says what it holds. A generic word such as `Content`, `Data` or `Manager` on its
  own is too vague: name it `CheckpointStateFolder`, not `ContentFolder`, because it holds the
  checkpoint state.
- A mapping's name identifies its outer key, such as `files_by_peer`. A method that returns a
  local copy of stored data says in its name that it returns the local copy, such as
  `_rolling_state_local()`.
- These rules apply to every name, including arguments, keyword arguments, attributes and type
  aliases. A parameter that holds a value is named like a variable. A parameter that holds a
  function is named like a function, for what calling it does.
- Drop articles and padding words from every name. Length is fine when every word earns it.
- Functions and variables use `snake_case`, classes use `PascalCase`, and constants use
  `UPPER_SNAKE_CASE`. Private methods start with an underscore: `_helper()`.

### Code style

- Prefer simple code that is easy to read. Avoid deeply nested dict and list comprehensions with
  complicated control flow.
- When a condition combines more than two checks, give each check a variable that describes the
  check, then combine those variables:

  ```python
  has_file = path in self.file_hashes
  in_immutable_collection = any(path.is_relative_to(p) for p in immutable_subpaths)
  denied = self.freeze_private_datasets and has_file and in_immutable_collection
  ```

- When an argument is a comprehension or an expression with several parts, assign the value to a
  variable whose name says what the value is, then pass the variable. For example,
  `peers_to_seed = sorted({*approved, *peer_emails})` before
  `self._readable_files_by_peer(peers_to_seed)`.
- Put a repeated value or a magic value in a module-level constant.
- Build strings with f-strings.
- Keep imports at the top of the file where possible, in this order: standard library,
  third-party, local. An import inside a function is fine only to break a circular import.
- Give every public function type hints.
- Remove code that adds no value, such as a method with no caller, a check that the caller or the
  callee already does, or a one-line helper with one caller.
- Write docstrings in Google style. When changing a function, update the function's docstring and
  every page in `docs/` or `dev-guidelines/` that describes the function. For a nested dict type,
  describe the keys and values at each level, for example `# peer email -> {path: hash}`.
- When you debug, add a print or a comment only where it is needed.

`ruff format` in pre-commit handles formatting, including the 88-character line length.

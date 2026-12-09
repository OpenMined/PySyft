# Development guidelines

These guidelines apply to all code in this repo. How we write about the code is in `language.md`.
Claude Code reads this file through `CLAUDE.md`. Every PR description rates the PR against the
high-level, mid-level and low-level sections below, and so does the `syft-pr-review` skill.

## High level

- **The right classes and functions.** Reuse an existing class when its responsibility fits. When
  adding a class, explain why the existing classes do not fit. Give each model a single domain
  responsibility: for example, do not combine job approval state and transport configuration in
  one model. Remove an abstraction that adds no behavior or useful separation, such as a base
  class with one subclass when the base class has no independent purpose.
- **The right place.** Put code where the responsibility is owned: per-peer setup where peers
  load, a role-specific step in that role's code, and permission edits in `syft-perms`. Run
  one-time setup at the relevant lifecycle step, such as peering or sign-in, rather than checking
  for the same setup on every load.
- **The right abstraction.** When the same problem appears in several callers or generated
  artifacts, look for a shared owner of that behavior before fixing each occurrence separately.
  Put the solution in that shared layer when the callers have the same requirements; keep
  caller-specific behavior in the callers. For example, if notebook wrappers repeatedly need the
  same sections, use a shared template with those sections pre-filled rather than repairing each
  generated wrapper. Do not introduce a shared abstraction for cases that do not yet exist.
- **PR size.** Describe the purpose of a PR in one sentence. A large PR is not automatically a
  problem, but all changes in the PR must serve the same purpose.
- **Justified complexity.** When a feature adds substantial complexity, such as logic across many
  code paths, explain why the feature needs that complexity. Do not build for unsupported
  hypothetical cases, such as a transport that does not exist yet.

## Mid level

### User-facing code

- Make common user actions easy without preventing less common actions. A user should be able to
  discover the common case through autocomplete and the docstring without consulting the docs.
  For example, `share_outputs_with_submitter` is a boolean for sharing outputs with the submitter,
  while `share_files` is a dict for sharing files with other parties. Raise when `share_files`
  is supplied together with a true `share_outputs_with_submitter` or
  `share_logs_with_submitter` flag.
- Users sometimes work directly with syftbox files and folders, so their layout and contents are
  part of the user experience as well as storage. Keep user-visible storage formats simple.
  Express shares in terms of files and email addresses, not internal item classes.
- Give analogous operations parallel method names, such as `share_logs()` and `share_outputs()`.
  Let users identify an object by stable identifiers, such as email and name, rather than by its
  position in a list.
- Choose defaults that match what each role usually wants. For a setting stored for later use,
  use `None` to mean "read the stored value" instead of overwriting that value with a new default.
- A warning or error names the attempted action, the affected object and the reason. When the
  system repairs state automatically, report what state was repaired.
- Document a new user-facing argument in `docs/`, not only in its docstring.

### Function and method structure

- Put the decision to perform an optional action in the caller, not in the function that performs
  the action. When the action function must make that decision itself, prefix its name with
  `maybe_`, as in `maybe_do_x()`.

  Apply the same rule to a function that returns either a value to use or `None` to mean "skip
  this action". Ask whether to perform the action with a separate predicate instead:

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
- Keep orchestration and implementation details apart. A high-level function coordinates the
  steps by calling other functions. For example, a function in the connection router could be:

  ```python
  recipients = get_recipients()
  encrypted_msg = encrypt(message)
  signed_and_encrypted_msg = sign(encrypted_msg)
  send(signed_and_encrypted_msg)
  ```

  A low-level function performs a specific step, such as writing files and their permissions to a
  folder. When an orchestration function needs to process a low-level result, keep that processing
  minimal or move the processing into a helper. For example, put the logic that transforms the
  result of `Y.Z()` in a helper instead of placing the transformation among orchestration steps.
  Let helpers prepare data; let the orchestration method decide when to save and send the data.

- Give a function or method one responsibility. When a function performs two distinct
  responsibilities, split the function.

### Consistency

- Avoid duplicating substantial behavior. When two callers need the same work, put that work in
  one function and call the function from both places. A repeated line or two is fine when
  extracting a helper would add more indirection than value.
- Keep one authoritative source for each piece of state. A cache may hold a copy of authoritative
  state. Keep authoritative state on the object the state describes, not in a separate dict keyed
  by the object's id.
- Handle equivalent cases through one code path. When callers must provide a value, make the
  argument required instead of adding an optional argument and a fallback path.
- Remove obsolete names when renaming a concept. Update all uses of the concept without retaining
  an alias.
- Use the existing name for a concept instead of introducing a synonym.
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

These goals limit latency and support state recovery after a user signs back in. Consider all
three goals whenever you add a Drive API call. In practice:

- List a folder once, then download its files in parallel. Do not list the folder again for each
  file.
- Reuse known ids, such as cached folder ids or a file's known parent id, instead of fetching the
  ids again.
- Batch small files into one message, subject to the limit for that message type; for example,
  watcher messages use `MAX_MESSAGE_SIZE` in `syft/sync/sync/send_queue.py`.
- Share a file with a read grant, not with a copy, and do not write the same data twice.
- When changing a code path that calls Drive, count the Drive API calls for that path before and
  after the change.

### Error handling

Raise errors by default. Do not return a bool or `None` to signal that an operation failed. A
predicate such as `log_is_truncated()` returns a bool to answer its question, but must not convert
an error into `False`.

- In a loop over peers, messages or files, log the failed item and its error, then skip the item so
  processing can continue for the remaining items. Retry a failed send up to the applicable retry
  limit, then log the failure and drop the failed message. Use the existing send retry policy
  where applicable rather than introducing an unrelated limit.
- Raise on invalid input from the caller. For data received from a peer, retain the valid part
  rather than discarding valid data along with invalid data.

### State

When adding state, check whether the stored state needs a version so a syftbox can be restored
correctly. A cache does not need a version when starting with an empty cache is safe. When changing
a stored format, increase the format version and retain support for reading the old version.

- Keep stored representations simple: use bytes rather than a union of content types, and store a
  path rather than another copy of a file.
- Normalize input, such as email addresses, once at the system boundary.

Define paths for folders that store state on disk in the relevant config class. Usually the path
is a field with a default. When the path depends on other config fields, such as `syftbox_folder`,
use a property. Do not construct those paths in the code that creates an object from the config.
The config then provides one place to find where the state is saved. For example,
`DataSiteWatcherCacheConfig.message_download_folder` gives `<syftbox>/.cache/watcher_messages/`.

### Tests

- Cover supported use cases and realistic failure cases. Keep test volume proportional to the
  behavior being tested; do not add many tests for scenarios that cannot happen.
  Security-related code needs good coverage.
- Write both a unit test and an integration test for a change when possible. Unit tests run in
  memory and are fast. Drive integration tests call Google Drive and are slow.
- The in-memory client runs the same code as the real client. Construct a test client from its
  config rather than patching the client after construction.
- Test a validation check in the tests for the class that owns the check. Cover each configuration
  mode that changes the code path, such as encryption on and off.
- A test name describes the behavior being tested without requiring a reader to open the test.
  A name of 5 or 6 words is fine. Drop articles and padding words:
  `test_no_hint_when_do_owns_no_jobs`, not
  `test_no_hint_when_the_do_owns_none_of_the_jobs`.
- Put tests for a component in a dedicated file, or in a dedicated folder when the component
  needs multiple test files.
- Drive integration tests call the real Drive API, so keep the number of calls low. One test may
  check several outcomes when all outcomes belong to a single flow.

Use the connection-specific pairing method to set up a pair of clients. Unit tests use
`SyftboxManager.pair_with_in_memory_connection`:

```python
ds_manager, do_manager = SyftboxManager.pair_with_in_memory_connection(
    use_in_memory_cache=True,  # or False for filesystem cache
    sync_automatically=False,  # Control sync timing in tests
)
```

Integration tests use `SyftboxManager.pair_with_google_drive_testing_connection`:

```python
ds_manager, do_manager = SyftboxManager.pair_with_google_drive_testing_connection(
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

- Use established terms, and the terms the code already uses. When the code says
  `read_permissions` everywhere, do not call it `disclosures` now. Prefer a plain word to jargon,
  and use the same term in the API, the helpers, the file names and the docs.
- A function or method name states the operation and its target. For example,
  `grant_review_folder_read()` is misleading if the function grants access to specific files
  rather than to the folder. A name that mentions only one of two operations is usually wrong
  unless the second operation is very small or part of the first.
- Put the subject in a function or method name: prefer `client.submit_job()` over
  `client.submit()`. A caller should know the operation and its target without opening the
  function. This matters even more with agentic coding, because we often no longer read every
  line. A user-facing API may sometimes use a shorter name, such as `client.submit()`, when the
  target is clear from the API context. Mention new or changed user-facing APIs in the PR
  description.
- Variable names are precise, but brief. When a folder is the review folder, name it
  `review_folder`, not `folder`.
- A variable name identifies the value as well as its state. Do not use `missing`, `pending` or
  `new` alone; use names such as `missing_files`, `pending_paths` or `new_hash`.
- A class name says what it holds. A generic word such as `Content`, `Data` or `Manager` on its
  own is too vague: name it `CheckpointStateFolder`, not `ContentFolder`, because it holds the
  checkpoint state.
- A mapping's name identifies its outer key, such as `files_by_peer`. A method that returns a
  local copy of stored data identifies the copy in its name, such as `_rolling_state_local()`.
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

- Assign an inline comprehension or expression to a named variable before passing the result to
  a function call.
- Put a repeated value or a magic value in a module-level constant.
- Build strings with f-strings.
- Keep imports at the top of the file where possible, in this order: standard library,
  third-party, local. An import inside a function is fine only to break a circular import.
- Give every public function type hints.
- Configure a class through its config, not through a callback set after construction.
- Remove code that adds no value, such as a method with no caller, a repeated check, or a
  one-line helper with one caller.
- Write docstrings in Google style. When changing a function, update the function's docstring and
  relevant docs. For a nested dict type, describe the keys and values at each level, for example
  `# peer email -> {path: hash}`.
- When debugging, add a print or a comment only where the debugging work needs the print or
  comment.

`ruff format` in pre-commit handles formatting, including the 88-character line length.

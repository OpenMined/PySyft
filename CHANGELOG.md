# Changelog

## Unreleased

- **Releases are frozen again, after the release.** `just post-release` writes
  the release artifacts and fixtures of the newest release, and the example
  files of syft's own state, from each package's release tag. The code in dev
  is tested against them, starting with 0.10.2 (syft-job 0.1.42, syft-dataset
  0.1.23). `test_post_release_ran.py` fails until the script ran for the newest
  release.
- **Migration versions reset.** Every protocol (`syft`, `syft-job`,
  `syft-dataset`) and every versioned object is back at version `0`, and the
  code for older protocols is gone: the old object versions and migrations, the
  flat and `v1`–`v3` job layouts, the flat dataset layout and its `""`
  collection variant, and the frozen release artifacts and fixtures of earlier
  releases. Jobs now live under `v0/` and dataset collections use the `v0`
  variant.
- **Protocol 0 stays open until 1.0.0.** Releases freeze no protocol and write
  no release artifacts or fixtures, so a change to a version-0 object needs no
  new version. The scripts that froze them are removed until then.
- **No compatibility with earlier releases.** This release reads no file and
  no peer that a release up to 0.10.1 wrote. Such a peer is refused with a
  clear reason. At login, a SyftBox written by an earlier release offers a
  fresh start (delete and recreate); without a terminal the login stops with
  instructions. Jobs and datasets of earlier releases are not listed.
  `MIN_SUPPORTED_SYFT_VERSION` is `0.10.2`.
- Removed compatibility code that was not tied to a protocol: the receipt of
  jobs that declare no submission hash (a job an api call becomes is received
  by its request), the back-fill of hashes and locks for jobs received before
  hashes existed, the replacement of the old read grant on a whole review
  folder, the back-fill of `requests/` folders for peers approved before api
  calls existed, job names holding an '@', `skip_job_names`,
  `SyftJobConfig.from_file`, the deprecated `VersionInfo.attestation_token`
  field, and cache files written before the cache version field existed.

## v0.10.0

- **Package renamed `syft-client` → `syft`.** Install with `pip install syft` and
  use `import syft as sy` (`import syft_client as sc` no longer works). Version
  numbering continues the PySyft lineage on PyPI: 0.10.0 follows syft-client
  0.1.117 and legacy PySyft 0.9.x. If you depend on the legacy PySyft ≤0.9 API,
  pin `syft<0.10`.
- `syft` is the sync engine only. `syft.login_do()` / `syft.login_ds()` return a
  `SyftboxManager` (peers + file sync); datasets and jobs (`create_dataset`,
  `submit_python_job`, `jobs`, `datasets`, `process_approved_jobs`, ...) are on
  `syft_rds.SyftRDSClient`: `pip install syft-rds` and
  `from syft_rds import login_do, login_ds`. Data owners running background
  services also install `syft-bg`. `syft` no longer depends on `syft-bg` or
  `syft-job`.
- Environment variables renamed, with no fallback to the old names:
  `SYFTCLIENT_TOKEN_PATH` → `SYFT_TOKEN_PATH`, `SYFTCLIENT_DEV_MODE` →
  `SYFT_DEV_MODE`, `SYFT_CLIENT_INSTALL_SOURCE` → `SYFT_INSTALL_SOURCE`.
- `MIN_SUPPORTED_SYFT_VERSION` is `0.10.0`: peers on syft-client 0.1.x are
  reported as incompatible. Every user sees the version-mismatch prompt on
  first login and must upgrade; 0.10.0 clients create fresh versioned folders
  on Google Drive.
- Enclave rebranded with the package: Docker Hub images are now
  `openminedreleasebot/syft-enclave` and `syft-enclave-inference` (old
  `syft-client-enclave*` images are not rebuilt), the attestation audience is
  `syft-attestation`, the version nonce is `syft-<version>`, and the enclave's
  HTTP landing/attestation JSON reports `service: syft-enclave` and `syft_version`.
  0.10.0 clients can only attest 0.10.0 images.

## v0.1.94

- #98 Fix truncated job logs when process exits quickly
- #97 Load datasets as DO on connect, make "any" datasets work on peer approval
- #96 Init version negotiation
- #95 Fix folder lookups to search within SyftBox folder
- #94 Add parallel dataset collection downloads for DS
- #93 Add parallel file downloads in DatasiteOutboxPuller
- #90 Cache datasets
- #88 Fix reversed path resolution in resolve_dataset_files_path
- #82 Fix loading of datasets
- #80 Init auto approve jobs
- #79 Improve pagination
- #78 Add timeout parameter to job execution methods
- #77 Fix SyftBoxManager peers attribute
- #74 Real peer requests
- #73 Datasets channel
- #72 Parquet computed field fix
- #71 Thread executor
- #69 Simpler folder job submission
- #64 Parquet fix
- #63 Add notification to syft-client

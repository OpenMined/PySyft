# Release Process

## Overview

Releases are managed through dedicated release branches. The mono repo release job handles publishing, tagging and bumping versions for all individual packages automatically.

## Version order

A release publishes the version that is **already on the branch**. The release then tags that version. After the tag, the release job bumps the version for the next release.

The version on a branch is always a version that is **not yet published**. Therefore one version string always refers to one build.

Do not change a version by hand before a release. The release job makes the bump.

## Before the first release from a machine or a new package

Each package uploads with its own PyPI token, stored as a repository secret: `PYPI_PASS_SYFT`, `PYPI_PASS_SYFT_RESTRICT`, `PYPI_PASS_SYFT_PERMISSIONS`, `PYPI_PASS_SYFT_PERMS`, `PYPI_PASS_SYFT_MIGRATION`, `PYPI_PASS_SYFT_DATASET`, `PYPI_PASS_SYFT_JOB`, `PYPI_PASS_SYFT_ENCLAVE` and `PYPI_PASS_SYFT_BG`. `syft-rds` uses trusted publishing instead: its PyPI trusted publisher names the workflow `cd-syft-rds.yml`, and the job runs in the `pypi` environment. Check that every secret exists (`gh secret list`); a missing one fails that package's upload.

## Steps

1. **Bring the release branch up to date with `dev`.** Release branches drop the patch number (`release/v0.10`), so every patch of a minor version is released from the same branch. `dev` is the default branch; `main` is the frozen legacy-PySyft branch.
   ```bash
   git fetch origin
   # Creates the branch for a new minor version, or fast-forwards it for a patch.
   git push origin origin/dev:refs/heads/release/vX.Y
   ```
   The push is refused if the branch has commits that `dev` lacks, such as a hotfix that was not merged back; merge `dev` into the branch in a PR instead. The release runs the workflows of the release branch, so an outdated branch runs outdated workflows.
2. **Run `CD - Monorepo` on the release branch**, from the Actions tab or with `gh workflow run cd-monorepo.yml --ref release/vX.Y -f bump_type=patch`. The run refuses any branch that is not `release/*`. It releases every package one after another, in dependency order: `syft-restrict`, `syft-permissions`, `syft-perms`, `syft-migration`, `syft-dataset`, `syft-job`, `syft`, `syft-rds`, `syft-enclave`, `syft-bg`. Release them together: a package released on its own can name a dependency version that is not on PyPI. Do not push to the release branch while the run is going: each job builds what the branch holds when the job starts, and a push that lands while a job runs makes that job's own push fail.
3. **Tests.** `run_tests` switches lint, unit and integration tests together. Turn it off only for a commit that already passed CI.
4. **The run publishes, tags, then bumps each package.** Do not edit a version by hand. Each job pushes its bump commit and its `<package>/vX.Y.Z` tag (`vX.Y.Z` for `syft`) together.
5. **If a job fails**, fix the cause and use **Re-run failed jobs** on the same run. A job whose version is already on PyPI skips the upload and goes on to tag and bump, so a re-run finishes a release that failed after its upload. Do not start a new run instead: the packages that already released were bumped, so a new run would release them again at the next version. If you must start a new run, deselect the packages that already released.
6. **After the run:**
   - Merge the release branch into `dev` in a PR. Run `uv lock` on that PR and commit `uv.lock`; the bump commits change only `pyproject.toml` files. On the same PR, run `just post-release` and commit what it writes (see [Release artifacts and fixtures](#release-artifacts-and-fixtures)); until then, `test_post_release_ran.py` fails.
   - Create the GitHub Release: `gh release create vX.Y.Z --verify-tag --generate-notes --notes-start-tag v<previous>`.
   - Rebuild the enclave image from the release tag, not from the branch, which already holds the next version. A verifier expects the enclave to run its own syft version, so clients of the new release reject an older image. From `packages/syft-enclave`, on a checkout of `vX.Y.Z`: `just build-push "X.Y.Z latest"` (needs `OM_DOCKER_LOGIN` and `OM_DOCKER_PW`), then update the image digest where the enclave is deployed (`just tinfoil-release X.Y.Z` for Tinfoil, `image_digest` in the Terraform variables for Confidential Space).
   - Add the release to `CHANGELOG.md`.

## Release artifacts and fixtures

The code in `dev` must keep working with the latest release. To test that, `just post-release` (`scripts/post_release.py`) freezes what the newest release of `syft`, `syft-job` and `syft-dataset` wrote:

- A release artifact records the object versions of the release, and the exact schema of each object version. The drift check compares the current models against the artifacts, so a released object version cannot change.
- A release fixture holds files exactly as the release wrote them, such as its version file and messages, its jobs or its datasets. `test_older_protocol_compatibility.py` reads them with the current code.
- For `syft`, an example file of each new version of its own state, such as a checkpoint or a rolling state. `test_own_state_fixtures.py` reads them with the current code.

The script checks out the newest release tag of each package in a temporary worktree, runs the package's scripts there, and copies what they write into your checkout. It never overwrites a file, so running it again is safe. It records each release in the package's `tests/migrations/latest_release.json`. `test_post_release_ran.py` fails once a release has bumped the version and the script has not run yet, so run it before the next release: that release then ships the artifacts of this one.

Before a release, `test_protocol_bump_not_missing` and `test_protocol_not_changed_without_bump` fail when the protocol changed but the protocol version constant did not. The test failure gives the name of the constant to bump.

The drift check has one known limit. A new protocol generation adds object versions, and no artifact freezes those versions until the release of that generation. The drift check therefore cannot see a change to them. Frequent releases keep this period short.

## Hotfixes

If a fix is needed after cutting the release branch, apply the hotfix directly to the release branch and re-release from there.

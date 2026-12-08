"""Freeze what the newest release wrote, so the code in dev is tested against it.

Run after every release, once the release branch is merged, and commit what it
writes in that PR (docs/release.md):

    just post-release

For syft, syft-job and syft-dataset, it checks out the newest release tag in a
temporary worktree with its own environment, so each package reports its
released version. It runs the package's post-release scripts there, and copies
what they write into this checkout: the release artifacts, the release fixtures
and, for syft, the example files of its own state. A file that already exists is
never overwritten. Then it records the release in the package's
tests/migrations/latest_release.json, which test_post_release_ran.py checks.
"""

import json
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
VERSION_PATTERN = r"(\d+)\.(\d+)\.(\d+)"


@dataclass(frozen=True)
class ReleasedPackage:
    """A package that is released on its own tag. Paths are relative to package_dir."""

    name: str
    tag_prefix: str
    package_dir: str
    version_file: str
    version_line_pattern: str
    scripts: tuple[str, ...]
    output_dirs: tuple[str, ...]

    @property
    def latest_release_path(self) -> Path:
        return REPO_ROOT / self.package_dir / "tests/migrations/latest_release.json"


PACKAGES = (
    ReleasedPackage(
        name="syft",
        tag_prefix="v",
        package_dir=".",
        version_file="syft/version.py",
        version_line_pattern=r'^SYFT_VERSION: str = "(.+)"$',
        scripts=(
            "scripts/export_release_artifact.py",
            "scripts/generate_release_fixture.py",
            "scripts/generate_own_state_fixtures.py",
        ),
        output_dirs=(
            "syft/migrations/history",
            "tests/migrations/p2p/fixtures",
            "tests/migrations/unit/fixtures",
        ),
    ),
    ReleasedPackage(
        name="syft-job",
        tag_prefix="syft-job/v",
        package_dir="packages/syft-job",
        version_file="pyproject.toml",
        version_line_pattern=r'^version = "(.+)"$',
        scripts=(
            "scripts/export_release_artifact.py",
            "scripts/generate_release_fixture.py",
        ),
        output_dirs=(
            "src/syft_job/migrations/history",
            "tests/migrations/p2p/fixtures",
        ),
    ),
    ReleasedPackage(
        name="syft-dataset",
        tag_prefix="syft-dataset/v",
        package_dir="packages/syft-datasets",
        version_file="pyproject.toml",
        version_line_pattern=r'^version = "(.+)"$',
        scripts=(
            "scripts/export_release_artifact.py",
            "scripts/generate_release_fixture.py",
        ),
        output_dirs=(
            "src/syft_datasets/migrations/history",
            "tests/migrations/p2p/fixtures",
        ),
    ),
)


def _version_key(version: str) -> tuple[int, ...]:
    return tuple(int(part) for part in re.fullmatch(VERSION_PATTERN, version).groups())


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=REPO_ROOT, check=True, capture_output=True, text=True
    ).stdout


def newest_released_version(package: ReleasedPackage) -> str:
    """The version of the newest release tag of package.

    Raises:
        SystemExit: when package has no release tag.
    """
    tag_pattern = re.compile(rf"^{re.escape(package.tag_prefix)}({VERSION_PATTERN})$")
    released_versions = [
        match.group(1)
        for tag in _git("tag", "--list", f"{package.tag_prefix}*").split()
        if (match := tag_pattern.match(tag))
    ]
    if not released_versions:
        sys.exit(f"No release tag of {package.name} found.")
    return max(released_versions, key=_version_key)


def dev_version(package: ReleasedPackage) -> str:
    """The version of package in this checkout: the version of its next release."""
    version_file = REPO_ROOT / package.package_dir / package.version_file
    match = re.search(package.version_line_pattern, version_file.read_text(), re.M)
    return match.group(1)


def recorded_released_version(package: ReleasedPackage) -> str | None:
    """The release that latest_release.json names, or None when there is none."""
    if not package.latest_release_path.exists():
        return None
    return json.loads(package.latest_release_path.read_text())["released_version"]


def run_scripts_on_release(package: ReleasedPackage, worktree: Path) -> None:
    """Run the post-release scripts of package in worktree, with its own environment.

    `--all-packages` installs every workspace package from worktree, so each one
    reports the version in its own pyproject.toml.

    Raises:
        SystemExit: when the release tag lacks one of the scripts.
    """
    for script in package.scripts:
        script_path = worktree / package.package_dir / script
        if not script_path.exists():
            sys.exit(f"{package.name} has no {script} at its release tag.")
        print(f"Running {script} of {package.name}")
        subprocess.run(
            ["uv", "run", "--project", str(worktree), "--all-packages", "--frozen"]
            + ["python", str(script_path)],
            cwd=worktree,
            check=True,
        )


def copy_new_files(package: ReleasedPackage, worktree: Path) -> None:
    """Copy the files that the scripts wrote in worktree, and this checkout lacks."""
    for output_dir in package.output_dirs:
        release_dir = worktree / package.package_dir / output_dir
        for release_file in sorted(release_dir.rglob("*")):
            relative_path = release_file.relative_to(worktree)
            checkout_file = REPO_ROOT / relative_path
            if release_file.is_file() and not checkout_file.exists():
                checkout_file.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(release_file, checkout_file)
                print(f"Added {relative_path}")


def freeze_release(package: ReleasedPackage, released_version: str) -> None:
    """Write the artifacts and fixtures of a release of package into this checkout."""
    tag = f"{package.tag_prefix}{released_version}"
    with tempfile.TemporaryDirectory() as temp_dir:
        # Resolved, so the fixture scripts find the path they strip: on macOS the
        # temporary folder is behind a symlink.
        worktree = Path(temp_dir).resolve() / "release"
        _git("worktree", "add", "--detach", str(worktree), tag)
        try:
            run_scripts_on_release(package, worktree)
            copy_new_files(package, worktree)
        finally:
            _git("worktree", "remove", "--force", str(worktree))


def record_release(package: ReleasedPackage, released_version: str) -> None:
    latest_release = {
        "released_version": released_version,
        "next_version": dev_version(package),
    }
    package.latest_release_path.write_text(json.dumps(latest_release, indent=2) + "\n")
    print(
        f"Recorded {package.name} {released_version} in {package.latest_release_path}"
    )


def main() -> None:
    _git("fetch", "--tags", "origin")
    for package in PACKAGES:
        released_version = newest_released_version(package)
        if recorded_released_version(package) == released_version:
            print(f"{package.name} {released_version} is already frozen.")
            continue
        if _version_key(dev_version(package)) <= _version_key(released_version):
            sys.exit(
                f"{package.name} is still at {dev_version(package)} in this checkout. "
                "Merge the release branch first, so it holds the bumped version."
            )
        freeze_release(package, released_version)
        record_release(package, released_version)


if __name__ == "__main__":
    main()

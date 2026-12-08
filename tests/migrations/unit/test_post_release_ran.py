"""After every release, `just post-release` freezes what the release wrote
(docs/release.md). This test fails until it has run for the newest release."""

import json
from pathlib import Path

from syft.migrations.history import PACKAGE_ARTIFACTS_DIR
from syft.version import SYFT_VERSION

MIGRATION_TESTS_DIR = Path(__file__).parents[1]
LATEST_RELEASE_PATH = MIGRATION_TESTS_DIR / "latest_release.json"
P2P_FIXTURES_DIR = MIGRATION_TESTS_DIR / "p2p" / "fixtures"


def test_post_release_ran_for_newest_release():
    latest_release = json.loads(LATEST_RELEASE_PATH.read_text())
    # A release bumps the version, so the version no longer matches the record.
    assert latest_release["next_version"] == SYFT_VERSION, (
        f"syft {latest_release['next_version']} was released. Run "
        "`just post-release` and commit what it writes."
    )
    released_version = latest_release["released_version"]
    assert (PACKAGE_ARTIFACTS_DIR / f"syft-{released_version}.json").exists()
    assert list(P2P_FIXTURES_DIR.glob(f"syft-{released_version}-protocol*"))

from pathlib import Path

from syft_migration import ReleasedPackageProtocolInfo, ReleasedProtocol

from .registry import dataset_registry

# Release artifacts of past syft-dataset releases:
#   package-artifacts/syft-dataset-<package_version>.json  (every release)
#   protocols/protocol-<protocol_version>.json             (only when the protocol changed)
# Written after each release by `just post-release` (docs/release.md).
HISTORY_DIR = Path(__file__).parent / "history"
PACKAGE_ARTIFACTS_DIR = HISTORY_DIR / "package-artifacts"
PROTOCOLS_DIR = HISTORY_DIR / "protocols"


def register_historic_schemas() -> None:
    """Register the release artifacts of past releases into the dataset registry.

    Must run after the versioned models are imported: with
    ``raise_for_unknown_objects`` an artifact listing an object version this
    release cannot load fails at import time instead of at migration time.
    """
    for path in sorted(PACKAGE_ARTIFACTS_DIR.glob("*.json")):
        dataset_registry.register_released_package_protocol_info(
            ReleasedPackageProtocolInfo.load(path), raise_for_unknown_objects=True
        )
    for path in sorted(PROTOCOLS_DIR.glob("*.json")):
        dataset_registry.register_released_protocol(
            ReleasedProtocol.load(path), raise_for_unknown_objects=True
        )

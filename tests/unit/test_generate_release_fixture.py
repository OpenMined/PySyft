"""Check the events message that generate_release_fixture.py freezes."""

import importlib.util
import io
import tarfile
from pathlib import Path

from syft.sync.events.file_change_event import MESSAGE_JSON_NAME

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts" / "generate_release_fixture.py"


def test_fixture_events_message_has_content_files(tmp_path):
    spec = importlib.util.spec_from_file_location("generate_fixture_under_test", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.FIXTURES_DIR = tmp_path

    module.main()

    [blob_path] = tmp_path.glob("*/syfteventsmessagev3_*.tar.gz")
    with tarfile.open(fileobj=io.BytesIO(blob_path.read_bytes()), mode="r:gz") as tar:
        file_names = tar.getnames()
    assert file_names[0] == MESSAGE_JSON_NAME
    assert sorted(name.split("/")[0] for name in file_names[1:]) == ["content"] * 2

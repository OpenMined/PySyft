import json

import pytest
from pydantic import BaseModel

from syft.sync.utils.versioned_file import read_versioned_json


class _SampleModel(BaseModel):
    version: int
    value: str


def test_read_valid_versioned_json(tmp_path):
    path = tmp_path / "sample.json"
    path.write_text(json.dumps({"version": 1, "value": "ok"}))

    result = read_versioned_json(path, _SampleModel, max_version=1, kind="sample file")

    assert result == _SampleModel(version=1, value="ok")


def test_refuses_later_version(tmp_path):
    path = tmp_path / "sample.json"
    path.write_text(json.dumps({"version": 2, "value": "ok", "new_field": True}))

    with pytest.raises(ValueError, match="has version 2.*reads up to version 1"):
        read_versioned_json(path, _SampleModel, max_version=1, kind="sample file")


def test_refuses_missing_version(tmp_path):
    path = tmp_path / "sample.json"
    path.write_text(json.dumps({"value": "ok"}))

    with pytest.raises(ValueError, match="sample file"):
        read_versioned_json(path, _SampleModel, max_version=1, kind="sample file")


@pytest.mark.parametrize("raw", ["[]", "null", '"text"', "123"])
def test_refuses_non_object_json(tmp_path, raw):
    path = tmp_path / "sample.json"
    path.write_text(raw)

    with pytest.raises(ValueError, match="sample file"):
        read_versioned_json(path, _SampleModel, max_version=1, kind="sample file")


@pytest.mark.parametrize("bad_version", ["1", None, True, 1.5])
def test_refuses_non_int_version(tmp_path, bad_version):
    path = tmp_path / "sample.json"
    path.write_text(json.dumps({"version": bad_version, "value": "ok"}))

    with pytest.raises(ValueError, match="sample file"):
        read_versioned_json(path, _SampleModel, max_version=1, kind="sample file")


def test_refuses_invalid_json(tmp_path):
    path = tmp_path / "sample.json"
    path.write_text("{not valid json")

    with pytest.raises(ValueError):
        read_versioned_json(path, _SampleModel, max_version=1, kind="sample file")

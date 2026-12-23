"""The replies of the TURN Cloud Function: to a Firebase ID token that it cannot
verify, and to users with and without a peer. Only the function's own
environment has the Firebase libraries, so the tests run the function with
stand-ins for them and for Cloudflare."""

import importlib.util
import json
import sys
import types
from pathlib import Path
from collections.abc import Callable
from typing import Any

import pytest

FUNCTIONS_FOLDER = Path(__file__).parents[3] / "infra" / "firebase" / "functions"
# verify_id_token raises a ValueError like this one when the function's
# project is not set up.
SERVER_DETAIL = "Failed to ascertain project ID from the credential"
DS_DECODED_TOKEN = {"email": "DS@example.com", "email_verified": True}
# The acl/ key of DS_DECODED_TOKEN's email, and of a peer that it accepts.
DS_KEY = "ds@example,com"
DO_KEY = "do@example,com"
ICE_SERVERS = [{"urls": "turn:turn.example.com:3478"}]


class InvalidIdTokenError(Exception):
    pass


def refuse_token(token: str) -> dict:
    raise ValueError(SERVER_DETAIL)


def accept_ds_token(token: str) -> dict:
    return DS_DECODED_TOKEN


class Request:
    def __init__(self, headers: dict[str, str]):
        self.headers = headers


class Response:
    def __init__(self, body: str, status: int, content_type: str):
        self.body = body
        self.status = status


class SecretParam:
    def __init__(self, name: str):
        self.name = name
        self.value = f"{name}-value"


class DatabaseNode:
    """A node of the database, as ``firebase_admin.db.reference`` gives it."""

    def __init__(self, value: Any):
        self._value = value

    def get(self) -> Any:
        return self._value


def stand_in_module(name: str, **attributes: Any) -> types.ModuleType:
    module = types.ModuleType(name)
    module.__dict__.update(attributes)
    return module


def load_turn_function(
    monkeypatch: pytest.MonkeyPatch,
    verify_id_token: Callable[[str], dict],
    acl_by_owner_key: dict[str, dict[str, bool]],
) -> Callable[[Request], Response]:
    """The function in main.py, with stand-ins for the Firebase libraries and
    Cloudflare. ``acl_by_owner_key`` is the acl/ node of the database."""
    auth = stand_in_module(
        "firebase_admin.auth",
        verify_id_token=verify_id_token,
        InvalidIdTokenError=InvalidIdTokenError,
    )
    db = stand_in_module(
        "firebase_admin.db",
        reference=lambda path: DatabaseNode(
            acl_by_owner_key.get(path.removeprefix("acl/"))
        ),
    )
    https_fn = stand_in_module(
        "firebase_functions.https_fn",
        on_request=lambda **options: lambda function: function,
        Request=Request,
        Response=Response,
    )
    stand_ins = [
        stand_in_module(
            "firebase_admin", auth=auth, db=db, initialize_app=lambda: None
        ),
        stand_in_module("firebase_functions", https_fn=https_fn),
        stand_in_module("firebase_functions.params", SecretParam=SecretParam),
        stand_in_module(
            "cloudflare_turn",
            CloudflareTurnConfig=lambda **settings: settings,
            generate_ice_servers=lambda config: ICE_SERVERS,
        ),
    ]
    for module in stand_ins:
        monkeypatch.setitem(sys.modules, module.__name__, module)
    spec = importlib.util.spec_from_file_location(
        "turn_function", FUNCTIONS_FOLDER / "main.py"
    )
    main = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(main)
    return main.turn_credentials


def test_refused_token_reply_hides_exception_text(monkeypatch):
    turn_credentials = load_turn_function(monkeypatch, refuse_token, {})

    response = turn_credentials(Request({"Authorization": "Bearer bad-token"}))

    assert response.status == 401
    assert SERVER_DETAIL not in json.loads(response.body)["error"]


def test_user_without_peer_gets_no_credentials(monkeypatch):
    turn_credentials = load_turn_function(monkeypatch, accept_ds_token, {})

    response = turn_credentials(Request({"Authorization": "Bearer ds-token"}))

    assert response.status == 403


def test_user_with_peer_gets_credentials(monkeypatch):
    acl_by_owner_key = {DS_KEY: {DO_KEY: True}}
    turn_credentials = load_turn_function(
        monkeypatch, accept_ds_token, acl_by_owner_key
    )

    response = turn_credentials(Request({"Authorization": "Bearer ds-token"}))

    assert response.status == 200
    assert json.loads(response.body)["ice_servers"] == ICE_SERVERS


def test_user_with_unverified_email_gets_no_credentials(monkeypatch):
    acl_by_owner_key = {DS_KEY: {DO_KEY: True}}
    turn_credentials = load_turn_function(
        monkeypatch,
        lambda token: {**DS_DECODED_TOKEN, "email_verified": False},
        acl_by_owner_key,
    )

    response = turn_credentials(Request({"Authorization": "Bearer ds-token"}))

    assert response.status == 403


def test_user_who_refuses_every_peer_gets_no_credentials(monkeypatch):
    acl_by_owner_key = {DS_KEY: {DO_KEY: False}}
    turn_credentials = load_turn_function(
        monkeypatch, accept_ds_token, acl_by_owner_key
    )

    response = turn_credentials(Request({"Authorization": "Bearer ds-token"}))

    assert response.status == 403

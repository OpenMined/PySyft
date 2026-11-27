"""Fixtures for the tests of WebRTC mode on the Firebase emulators."""

import pytest

from syft.sync.connections.webrtc.firebase import key_attestation
from tests.integration.webrtc.firebase_emulators import (
    GOOGLE,
    clear_emulators,
    running_emulators,
)


@pytest.fixture(scope="session")
def running_firebase_emulators():
    with running_emulators():
        yield


@pytest.fixture
def firebase_emulators(running_firebase_emulators, monkeypatch):
    """The emulators, with no users and no documents. The pk_tokens of the
    sign-ins are checked with the key of ``GOOGLE``."""
    clear_emulators()
    monkeypatch.setattr(key_attestation, "google_signing_key", GOOGLE.signing_key)

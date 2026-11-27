"""The checks of DatabasePeeringConfig, which need no database."""

import pytest

from syft.sync.connections.webrtc.firebase.database_peering import (
    DatabasePeeringConfig,
)
from syft.sync.connections.webrtc.firebase.key_attestation import KeyAttestation
from tests.unit.webrtc.fake_google import FakeGoogle

DS = "ds@example.com"
OTHER = "other@example.com"


def test_attestation_of_other_email_is_refused(tmp_path):
    attestation = KeyAttestation({}, FakeGoogle().pk_token(OTHER, "nonce"), "r", "s")

    with pytest.raises(ValueError, match=OTHER):
        DatabasePeeringConfig(DS, tmp_path, attestation)

"""Peer-related exceptions for syft."""


class SyftPeerNotReadyError(ValueError):
    """A peer is known but not yet usable for the operation.

    Carries the cause and the remedy separately so callers — a readiness
    helper, or a diagnostic — can show either one on its own.

    Subclasses ValueError because these conditions were reported as a bare
    ValueError before, and callers catch that.
    """

    def __init__(self, peer_email: str, cause: str, remedy: str):
        self.peer_email = peer_email
        self.cause = cause
        self.remedy = remedy
        super().__init__(f"{cause} {remedy}")

    def __reduce__(self):
        # BaseException rebuilds from self.args, which holds only the message.
        return (type(self), (self.peer_email, self.cause, self.remedy))


class UnprovenKeyBundleError(ValueError):
    """A peer published a key bundle that is not proven to be its own, so this
    client does not keep it."""

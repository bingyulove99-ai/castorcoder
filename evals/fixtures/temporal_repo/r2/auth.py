"""Access token policy (2025 revision)."""


def token_ttl() -> int:
    """Lifetime in seconds of an access token before refresh."""
    return 900

"""Access token policy (2023 revision)."""


def token_ttl_legacy() -> int:
    """Lifetime in seconds of an access token before refresh."""
    return 3600

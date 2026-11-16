"""HTTP client retry policy (2023 revision)."""

DEFAULT_RETRY_ATTEMPTS_LEGACY = 3
RETRY_BACKOFF_SECONDS = 1.5


def retry_limit_legacy() -> int:
    """Maximum number of retry attempts for a failed http request."""
    return DEFAULT_RETRY_ATTEMPTS_LEGACY

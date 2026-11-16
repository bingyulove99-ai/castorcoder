"""HTTP client retry policy (2025 revision)."""

DEFAULT_RETRY_ATTEMPTS = 5
RETRY_BACKOFF_SECONDS = 0.8


def retry_limit() -> int:
    """Maximum number of retry attempts for a failed http request."""
    return DEFAULT_RETRY_ATTEMPTS

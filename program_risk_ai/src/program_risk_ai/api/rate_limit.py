"""
rate_limit.py - In-memory rate limiter for the prediction API.

Why this module exists:
    Without rate limiting, a single client could overwhelm the API with
    requests, degrading service for other users. This implementation uses
    a sliding window counter per client IP address stored in memory.

Design decisions:
    - In-memory storage is sufficient for a single-process demo deployment.
      For multi-process or distributed deployments, this would need to be
      replaced with a shared store (Redis, etc.).
    - We use a sliding window algorithm rather than a fixed window to avoid
      the "boundary burst" problem where a client can make 2x the allowed
      requests by timing requests at window boundaries.
    - The rate limiter is implemented as a FastAPI dependency so it can be
      applied to individual routes or the entire router.
    - Client identification uses the X-Forwarded-For header (for proxied
      requests) with fallback to the direct client IP.
"""

from __future__ import annotations

import time
from collections import defaultdict, deque
from typing import Deque

from fastapi import HTTPException, Request, status


class SlidingWindowRateLimiter:
    """
    Sliding window rate limiter using a deque of request timestamps per client.

    The sliding window approach tracks the exact timestamps of recent requests
    and counts how many fall within the current window. This is more accurate
    than a fixed window counter but uses slightly more memory.

    Attributes:
        max_requests: Maximum number of requests allowed per window.
        window_seconds: Duration of the sliding window in seconds.
        _request_log: Dict mapping client key -> deque of request timestamps.
    """

    def __init__(self, max_requests: int = 60, window_seconds: int = 60) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        # defaultdict automatically creates a new deque for unknown clients.
        self._request_log: dict[str, Deque[float]] = defaultdict(deque)

    def is_allowed(self, client_key: str) -> tuple[bool, int]:
        """
        Check whether a request from the given client is allowed.

        This method is NOT thread-safe. For production use, add a lock
        or use an atomic data store. For this demo, single-threaded
        uvicorn is assumed.

        Args:
            client_key: Unique identifier for the client (e.g., IP address).

        Returns:
            Tuple of (allowed: bool, remaining: int).
            allowed=True means the request is permitted.
            remaining is the number of requests left in the current window.
        """
        now = time.monotonic()
        window_start = now - self.window_seconds

        # Get this client's request log.
        log = self._request_log[client_key]

        # Remove timestamps outside the current window (sliding window cleanup).
        while log and log[0] < window_start:
            log.popleft()

        # Check if the client has exceeded the limit.
        if len(log) >= self.max_requests:
            remaining = 0
            return False, remaining

        # Record this request.
        log.append(now)
        remaining = self.max_requests - len(log)
        return True, remaining

    def get_reset_time(self, client_key: str) -> float:
        """
        Get the time (in seconds from now) until the oldest request expires.

        Args:
            client_key: Client identifier.

        Returns:
            Seconds until the rate limit window resets for this client.
        """
        log = self._request_log.get(client_key)
        if not log:
            return 0.0
        oldest = log[0]
        reset_in = (oldest + self.window_seconds) - time.monotonic()
        return max(0.0, reset_in)


# Module-level singleton. Created once at import time.
# The config values are set when the API app starts.
_limiter: SlidingWindowRateLimiter | None = None


def init_rate_limiter(max_requests: int = 60, window_seconds: int = 60) -> None:
    """
    Initialize the module-level rate limiter with config values.

    Call this once at API startup before any requests are processed.

    Args:
        max_requests: Maximum requests per window.
        window_seconds: Window duration in seconds.
    """
    global _limiter
    _limiter = SlidingWindowRateLimiter(
        max_requests=max_requests,
        window_seconds=window_seconds,
    )


def get_client_key(request: Request) -> str:
    """
    Extract a client identifier from the request.

    Checks X-Forwarded-For first (for requests behind a reverse proxy),
    then falls back to the direct client IP.

    Args:
        request: FastAPI Request object.

    Returns:
        Client identifier string (IP address).
    """
    forwarded_for = request.headers.get("X-Forwarded-For")
    if forwarded_for:
        # X-Forwarded-For can contain a comma-separated list; take the first.
        return forwarded_for.split(",")[0].strip()
    if request.client:
        return request.client.host
    return "unknown"


async def rate_limit_dependency(request: Request) -> None:
    """
    FastAPI dependency that enforces rate limiting.

    Raises HTTP 429 if the client has exceeded the rate limit.
    Adds rate limit headers to the response for client awareness.

    Usage:
        @router.post("/api/predict", dependencies=[Depends(rate_limit_dependency)])
        async def predict(...): ...

    Args:
        request: FastAPI Request object.

    Raises:
        HTTPException: 429 Too Many Requests if rate limit exceeded.
    """
    if _limiter is None:
        # Rate limiter not initialized; allow all requests.
        return

    client_key = get_client_key(request)
    allowed, remaining = _limiter.is_allowed(client_key)

    # Add rate limit headers to the response.
    # These headers follow the IETF draft standard for rate limit headers.
    request.state.rate_limit_remaining = remaining
    request.state.rate_limit_limit = _limiter.max_requests

    if not allowed:
        reset_in = _limiter.get_reset_time(client_key)
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail={
                "error": "rate_limit_exceeded",
                "message": (
                    f"Rate limit of {_limiter.max_requests} requests per "
                    f"{_limiter.window_seconds}s exceeded."
                ),
                "retry_after_seconds": round(reset_in, 1),
            },
            headers={"Retry-After": str(int(reset_in) + 1)},
        )

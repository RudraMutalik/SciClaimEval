"""Async rate limiter for API calls (token bucket algorithm)."""

from __future__ import annotations

import asyncio
import logging
import time

logger = logging.getLogger(__name__)


class AsyncRateLimiter:
    """Token-bucket rate limiter shared across all backends.

    Parameters
    ----------
    max_per_minute : int
        Maximum requests allowed per minute.
    """

    def __init__(self, max_per_minute: int = 18) -> None:
        self._max_per_minute = max_per_minute
        self._interval = 60.0 / max_per_minute  # seconds between tokens
        self._lock = asyncio.Lock()
        self._last_request_time: float = 0.0

    async def acquire(self) -> None:
        """Wait until a request slot is available."""
        async with self._lock:
            now = time.monotonic()
            elapsed = now - self._last_request_time
            if elapsed < self._interval:
                wait_time = self._interval - elapsed
                logger.debug("Rate limiter: waiting %.2fs", wait_time)
                await asyncio.sleep(wait_time)
            self._last_request_time = time.monotonic()

    async def wait_until_reset(self, reset_ms: int | None = None) -> None:
        """Sleep until a rate-limit reset time (from X-RateLimit-Reset header).

        Parameters
        ----------
        reset_ms : int | None
            Unix timestamp in milliseconds when the rate limit resets.
            If None, sleeps for 60 seconds as a safe fallback.
        """
        if reset_ms is not None:
            now_ms = int(time.time() * 1000)
            wait_s = max((reset_ms - now_ms) / 1000.0, 1.0)
        else:
            wait_s = 60.0

        wait_s = min(wait_s, 120.0)  # cap at 2 minutes
        logger.info("Rate limit hit — sleeping %.1fs until reset", wait_s)
        await asyncio.sleep(wait_s)

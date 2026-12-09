"""Per-user token bucket. capacity = burst size, refill_per_s = sustained rate (both configurable via env)."""
from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field


@dataclass
class _Bucket:
    tokens: float
    updated: float = field(default_factory=time.monotonic)


class RateLimiter:
    def __init__(self, capacity: int, refill_per_s: float) -> None:
        self.capacity, self.refill = capacity, refill_per_s
        self._buckets: dict[str, _Bucket] = {}
        self._lock = asyncio.Lock()

    async def acquire(self, key: str, cost: float = 1.0) -> tuple[bool, float]:
        """Returns (allowed, retry_after_seconds)."""
        async with self._lock:
            now = time.monotonic()
            b = self._buckets.setdefault(key, _Bucket(float(self.capacity), now))
            b.tokens = min(self.capacity, b.tokens + (now - b.updated) * self.refill)
            b.updated = now
            if b.tokens >= cost:
                b.tokens -= cost
                return True, 0.0
            return False, (cost - b.tokens) / self.refill if self.refill > 0 else 60.0

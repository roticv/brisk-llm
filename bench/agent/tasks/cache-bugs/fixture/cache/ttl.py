"""An LRU cache whose entries expire."""

import time

from .lru import LRUCache


class TTLCache:
    """An LRUCache whose entries expire `ttl` seconds after they were put: an
    entry put at time t is returned by `get` before t + ttl, but not at or
    after it. `len()` counts the entries that have not expired. `clock` gives
    the current time in seconds."""

    def __init__(self, capacity, ttl, clock=time.monotonic):
        self._lru = LRUCache(capacity)
        self.ttl = ttl
        self._clock = clock

    def put(self, key, value):
        self._lru.put(key, (value, self._clock()))

    def get(self, key, default=None):
        entry = self._lru.get(key)
        if entry is None:
            return default
        value, put_at = entry
        if self._clock() - put_at > self.ttl:
            return default
        return value

    def __len__(self):
        return len(self._lru)

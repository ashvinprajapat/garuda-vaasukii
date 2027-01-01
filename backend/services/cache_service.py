import threading
import time
from typing import Any, Optional


class TTLCache:
    """Simple thread-safe in-memory TTL cache to avoid repeated web requests."""

    def __init__(self, max_items: int = 256):
        self._store: dict[str, tuple[float, Any]] = {}
        self._max_items = max_items
        self._lock = threading.Lock()

    def get(self, key: str) -> Optional[Any]:
        now = time.monotonic()
        with self._lock:
            entry = self._store.get(key)
            if not entry:
                return None
            expires_at, value = entry
            if now >= expires_at:
                self._store.pop(key, None)
                return None
            return value

    def set(self, key: str, value: Any, ttl_seconds: int = 600) -> None:
        if ttl_seconds <= 0:
            return
        expires_at = time.monotonic() + ttl_seconds
        with self._lock:
            if len(self._store) >= self._max_items:
                # Drop expired entries first, then oldest entry.
                now = time.monotonic()
                expired_keys = [k for k, (exp, _) in self._store.items() if now >= exp]
                for k in expired_keys:
                    self._store.pop(k, None)
                if len(self._store) >= self._max_items:
                    oldest_key = next(iter(self._store))
                    self._store.pop(oldest_key, None)
            self._store[key] = (expires_at, value)

    def clear(self) -> None:
        with self._lock:
            self._store.clear()


search_cache = TTLCache(max_items=128)
page_cache = TTLCache(max_items=256)

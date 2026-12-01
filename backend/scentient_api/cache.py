"""A small thread-safe LRU cache with hit/miss counters, switchable off for benchmarking."""

import threading
from collections import OrderedDict
from collections.abc import Callable, Hashable
from typing import Any


class LRUCache:
    def __init__(self, maxsize: int = 2048, enabled: bool = True) -> None:
        self.maxsize = maxsize
        self.enabled = enabled
        self._data: OrderedDict[Hashable, Any] = OrderedDict()
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0

    def get_or_compute(self, key: Hashable, compute: Callable[[], Any]) -> Any:
        if not self.enabled:
            return compute()
        with self._lock:
            if key in self._data:
                self._data.move_to_end(key)
                self.hits += 1
                return self._data[key]
        value = compute()  # computed outside the lock; a rare duplicate computation is harmless
        with self._lock:
            self.misses += 1
            self._data[key] = value
            self._data.move_to_end(key)
            while len(self._data) > self.maxsize:
                self._data.popitem(last=False)
        return value

    def stats(self) -> dict[str, int | bool]:
        return {"enabled": self.enabled, "size": len(self._data), "hits": self.hits, "misses": self.misses}

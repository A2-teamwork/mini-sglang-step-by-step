"""Small token-prefix cache with longest-prefix lookup and LRU eviction."""
from collections import OrderedDict
from dataclasses import dataclass


@dataclass
class PrefixEntry:
    tokens: tuple[int, ...]
    value: object
    refcount: int = 0


class PrefixCache:
    def __init__(self, capacity=128):
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self.capacity = capacity
        self._entries = OrderedDict()

    def insert(self, tokens, value):
        key = tuple(tokens)
        if not key:
            raise ValueError("prefix cannot be empty")
        entry = self._entries.pop(key, None) or PrefixEntry(key, value)
        entry.value = value
        self._entries[key] = entry
        self._evict()
        return entry

    def lookup(self, tokens):
        sequence = tuple(tokens)
        for length in range(len(sequence), 0, -1):
            key = sequence[:length]
            entry = self._entries.get(key)
            if entry is not None:
                self._entries.move_to_end(key)
                return entry
        return None

    def acquire(self, tokens):
        entry = self.lookup(tokens)
        if entry is None:
            return None
        entry.refcount += 1
        return entry

    def release(self, tokens):
        key = tuple(tokens)
        entry = self._entries.get(key)
        if entry is None:
            raise KeyError(key)
        if entry.refcount <= 0:
            raise ValueError("prefix is not acquired")
        entry.refcount -= 1
        self._evict()

    def _evict(self):
        while len(self._entries) > self.capacity:
            key, entry = next(iter(self._entries.items()))
            if entry.refcount:
                self._entries.move_to_end(key)
                if all(item.refcount for item in self._entries.values()):
                    break
            else:
                self._entries.popitem(last=False)

    def __len__(self):
        return len(self._entries)

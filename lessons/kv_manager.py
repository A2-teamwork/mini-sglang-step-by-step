"""A small block allocator used to reason about paged KV memory."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Allocation:
    request_id: int
    blocks: tuple[int, ...]


class BlockPool:
    def __init__(self, block_count, tokens_per_block):
        if block_count <= 0 or tokens_per_block <= 0:
            raise ValueError("block_count and tokens_per_block must be positive")
        self.tokens_per_block = tokens_per_block
        self._free = list(range(block_count))
        self._owned = {}

    def reserve(self, request_id, token_count):
        needed = (token_count + self.tokens_per_block - 1) // self.tokens_per_block
        if request_id in self._owned:
            raise ValueError("request already owns blocks")
        if needed > len(self._free):
            raise MemoryError("not enough KV blocks")
        blocks = tuple(self._free[:needed])
        del self._free[:needed]
        allocation = Allocation(request_id, blocks)
        self._owned[request_id] = allocation
        return allocation

    def release(self, request_id):
        allocation = self._owned.pop(request_id, None)
        if allocation is None:
            raise KeyError(request_id)
        self._free.extend(allocation.blocks)
        self._free.sort()

    def free_blocks(self):
        return len(self._free)

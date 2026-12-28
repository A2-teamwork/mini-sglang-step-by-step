"""A small block allocator used to reason about paged KV memory."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Allocation:
    request_id: int
    blocks: tuple[int, ...]


@dataclass(frozen=True)
class CacheSlot:
    block: int
    offset: int


class PageTable:
    """CPU reference page table mapping logical token positions to blocks."""

    def __init__(self, allocation, tokens_per_block):
        if tokens_per_block <= 0:
            raise ValueError("tokens_per_block must be positive")
        self.allocation = allocation
        self.tokens_per_block = tokens_per_block

    def slot(self, token_index):
        if token_index < 0:
            raise ValueError("token_index must be non-negative")
        block_index, offset = divmod(token_index, self.tokens_per_block)
        if block_index >= len(self.allocation.blocks):
            raise IndexError("token index exceeds allocation")
        return CacheSlot(self.allocation.blocks[block_index], offset)

    def slots(self, token_count):
        if token_count < 0:
            raise ValueError("token_count must be non-negative")
        return tuple(self.slot(i) for i in range(token_count))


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

    def page_table(self, request_id):
        allocation = self._owned.get(request_id)
        if allocation is None:
            raise KeyError(request_id)
        return PageTable(allocation, self.tokens_per_block)

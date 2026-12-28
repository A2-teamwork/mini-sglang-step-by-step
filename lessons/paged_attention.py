"""Readable CPU reference for attention over a block/page table."""
import math

import torch


def paged_attention(query, key_pages, value_pages, page_table, token_count):
    """Attend to the first ``token_count`` logical tokens in paged K/V.

    Shapes are ``query[h, d]``, ``pages[b, t, h, d]`` and the same for values.
    The implementation gathers pages before applying ordinary scaled dot
    product attention. Production kernels stream pages without this gather.
    """
    if query.ndim != 2 or key_pages.ndim != 4 or value_pages.ndim != 4:
        raise ValueError("query must be [heads, dim], pages must be [blocks, tokens, heads, dim]")
    if key_pages.shape != value_pages.shape:
        raise ValueError("key_pages and value_pages must have the same shape")
    blocks, tokens_per_block, heads, dim = key_pages.shape
    if query.shape != (heads, dim):
        raise ValueError("query head shape does not match pages")
    if token_count <= 0:
        raise ValueError("token_count must be positive")
    slots = page_table.slots(token_count)
    keys = torch.stack([key_pages[slot.block, slot.offset] for slot in slots])
    values = torch.stack([value_pages[slot.block, slot.offset] for slot in slots])
    scores = torch.einsum("hd,thd->ht", query, keys) / math.sqrt(dim)
    weights = torch.softmax(scores, dim=-1)
    return torch.einsum("ht,thd->hd", weights, values)

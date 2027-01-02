"""Global attention for variable-length rows and offset-aligned cache chunks."""
from typing import NamedTuple

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


QUERY_TILE = 128


class PackedAttention(NamedTuple):
    document: torch.Tensor
    # Per-row exclusive ends for disjoint contiguous documents.
    ends: tuple[tuple[int, ...], ...] | None


def packed_attention(document):
    # CUDA graph replay may replace every ID. Never specialize on captured IDs.
    if torch.compiler.is_compiling() or document.device.type != 'cpu':
        return PackedAttention(document, None)
    rows = []
    for row in document.tolist():
        seen, ends = set(), []
        for i, value in enumerate(row):
            if not i or value != row[i - 1]:
                if value in seen or len(seen) >= 128:
                    return PackedAttention(document, None)
                if i:
                    ends.append(i)
                seen.add(value)
        rows.append(tuple(ends + [len(row)]))
    return PackedAttention(document, tuple(rows))


def _tile(q, k, v, valid, document):
    end, size = k.size(2), q.size(2)
    keys = torch.arange(end, device=q.device)
    causal = keys[-size:, None] >= keys
    if document is not None:
        rows = document[:, end - size:end, None]
        mask = causal & (rows == document[:, None, :end])
        mask = mask[:, None]
    elif valid is not None:
        mask = causal & valid[:, None, :end]
        # As in the original native cache, empty rows attend to themselves.
        mask = mask | (~mask.any(dim=-1, keepdim=True) & (keys[-size:, None] == keys))
        mask = mask[:, None]
    else:
        mask = causal
    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask)


def bounded_attention(q, k, v, *, valid=None, document=None):
    """Each query tile sees its own past, including the whole cached prefix."""
    count, total = q.size(2), k.size(2)
    backward = torch.is_grad_enabled() and (q.requires_grad or k.requires_grad or v.requires_grad)
    parts = []
    for lo in range(0, count, QUERY_TILE):
        hi = min(lo + QUERY_TILE, count)
        end = total - count + hi
        args = (q[:, :, lo:hi], k[:, :, :end], v[:, :, :end], valid, document)
        if backward:
            # Rebuild each mask on demand. Saving every tile would be quadratic.
            y = checkpoint(_tile, *args, use_reentrant=False, preserve_rng_state=False)
        else:
            y = _tile(*args)
        parts.append(y)
    return parts[0] if len(parts) == 1 else torch.cat(parts, dim=2)


def segmented_attention(q, k, v, plan):
    if plan.ends is None:
        return bounded_attention(q, k, v, document=plan.document)
    rows = []
    for i, ends in enumerate(plan.ends):
        pieces = []
        start = 0
        for end in ends:
            ix = (slice(i, i + 1), slice(None), slice(start, end))
            pieces.append(F.scaled_dot_product_attention(q[ix], k[ix], v[ix], is_causal=True))
            start = end
        rows.append(torch.cat(pieces, dim=2))
    return torch.cat(rows, dim=0)

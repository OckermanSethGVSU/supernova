"""Build packed per-query text filter masks using Triton kernels.

Each distinct phrase or domain match has a packed bitmap. Query masks
are formed by combining these bitmaps according to their OR/AND conditions.

- Contiguous slices use one kernel launch to combine and align bitmaps.
- Indexed slices first gather the selected row bits, then combine them.
  Shared phrase bitmaps are gathered only once.
- Query masks are written directly without intermediate combination tables.
- Host-side liveness checks skip empty bitmaps and combinations without
  device synchronization. Queries matching no rows are recorded in CellBits.
- Windowed bitmaps are processed sequentially, OR-ing each window's
  contribution into the output.

Output is byte-identical to the PyTorch implementation, including padding
bits (past the slice's last row), although no consumer reads those: the
top-K mask load and `pq_mask.unpack` stop at the slice's column count.

NOVA_BF_NO_TEXT_BITS_KERNEL disables the Triton path. An exception raised
while launching (compilation, argument binding, or an error the launch call
itself reports), other than out of memory, disables it for the remaining
process and that slice falls back to PyTorch. A fault while the kernel runs
on the GPU (e.g. an illegal address) is asynchronous: it surfaces at a
later synchronizing call outside the launch, is not caught here, and leaves
the CUDA context unusable, so there is no fallback for it. No sync is added
to catch such faults.
"""

from __future__ import annotations

import logging
import os

import numpy as np

logger = logging.getLogger(__name__)

ENV = "NOVA_BF_NO_TEXT_BITS_KERNEL"
BQ = 16          # queries per program (combine)
BP = 16          # parts per program (gather)
BW = 64          # output bytes per program
NUM_WARPS = 4
MAX_GRID_Y = 65535
# Bytes of `parts` summarised by one entry of `filters.TextPart.block_any`.
BLOCK_BYTES = 64
# Most (candidate parts x listed rows) bit checks `rows_part_live` makes to
# turn its block-level answer exact; above it the block-level answer (a
# superset of the live parts) is used as is. The check runs on the scan's
# consumer thread and only tightens the zero fill and the `dead` report, so
# it is kept small.
EXACT_ROWS_BUDGET = 1 << 16

_UNAVAILABLE: str | None = None
_LAUNCHES = 0
_SLICES = 0
_DECLINES: dict = {}
_QUERY_SLICES = 0        # (query, slice) pairs built by the kernels
_DEAD_QUERY_SLICES = 0   # of those, known to allow no real row of the slice
_ZERO_FILLED = 0         # of those, left out of the launch (all-zero bytes)

# Leave runtime values and alignment unspecialized so precompilation needs
# only one kernel version per ACCUM value. Slices requiring 64-bit indices
# or sizes are excluded to avoid additional Triton specializations.
_COMBINE_ARGS = ["PARTS", "part_stride", "src_lo", "src_hi", "AND_IDX", "n_and",
                 "OR_IDX", "n_or", "GROUP", "CQ", "PLIVE", "QLIST", "n_live", "OUT",
                 "w", "b0", "b1", "off", "j_lo", "j_hi"]
_GATHER_ARGS = ["PARTS", "part_stride", "src_lo", "src_hi", "USED", "n_used", "ROWS",
                "n", "P", "p_stride", "p_lo", "j_lo", "j_hi"]
# Largest value any runtime int argument may take (see above).
MAX_RUNTIME_INT = (1 << 31) - 1

try:
    import triton
    import triton.language as tl

    @triton.jit
    def _combined(PARTS, part_stride, src_lo, src_hi, s, ok, c, g,
                  AND_IDX, n_and, OR_IDX, n_or, PLIVE):
        # The rule's byte at source byte column `s` ([BQ, BW] int64) for each
        # query's combination `c` and OR group `g` ([BQ] int64); 0 where `ok`
        # is False or `s` is outside the resident window. Parts marked dead
        # in PLIVE read as 0 without a load. The index tensors are int64
        # (`TextPart.device_index`), so `c`, `g` and `p` are too, and every
        # product below is formed in int64.
        v = ok & (s >= src_lo) & (s < src_hi)
        col = s - src_lo
        ors = tl.zeros(s.shape, dtype=tl.int32)
        for t in range(n_or):
            p = tl.load(OR_IDX + g * n_or + t)
            pl = tl.load(PLIVE + p) != 0
            ors = ors | tl.load(PARTS + p[:, None] * part_stride + col,
                                mask=v & pl[:, None], other=0).to(tl.int32)
        ands = tl.full(s.shape, 0xFF, dtype=tl.int32)
        for t in range(n_and):
            p = tl.load(AND_IDX + c * n_and + t)
            pl = tl.load(PLIVE + p) != 0
            ands = ands & tl.load(PARTS + p[:, None] * part_stride + col,
                                  mask=v & pl[:, None], other=0).to(tl.int32)
        return tl.where(v, ors & ands, 0)

    @triton.jit(do_not_specialize=_COMBINE_ARGS,
                do_not_specialize_on_alignment=_COMBINE_ARGS)
    def _text_bits(PARTS, part_stride, src_lo, src_hi, AND_IDX, n_and, OR_IDX, n_or,
                   GROUP, CQ, PLIVE, QLIST, n_live, OUT, w, b0, b1, off, j_lo, j_hi,
                   ACCUM: tl.constexpr, BQ: tl.constexpr, BW: tl.constexpr):
        # One program: BQ of the listed queries (QLIST) x BW output bytes in
        # [j_lo, j_hi). PARTS holds source byte columns [src_lo, src_hi) with
        # row stride `part_stride`; output byte j holds bits off .. off + 7
        # of source bytes b0 + j and b0 + j + 1 (the second read as 0 at or
        # past b1).
        i = tl.program_id(0) * BQ + tl.arange(0, BQ)
        im = i < n_live
        q = tl.load(QLIST + i, mask=im, other=0).to(tl.int64)
        js = j_lo + tl.program_id(1) * BW + tl.arange(0, BW)
        jm = js < j_hi
        om = im[:, None] & jm[None, :]
        c = tl.load(CQ + q, mask=im, other=0)
        g = tl.load(GROUP + c, mask=im, other=0)
        js64 = js.to(tl.int64)
        s = b0 + js64[None, :] + tl.zeros([BQ, BW], dtype=tl.int64)
        acc = _combined(PARTS, part_stride, src_lo, src_hi, s, om, c, g,
                        AND_IDX, n_and, OR_IDX, n_or, PLIVE)
        if off > 0:
            nxt = _combined(PARTS, part_stride, src_lo, src_hi, s + 1,
                            om & (s + 1 < b1), c, g, AND_IDX, n_and, OR_IDX, n_or, PLIVE)
            acc = ((acc << off) & 0xFF) | (nxt >> (8 - off))
        dst = OUT + q[:, None] * w + js64[None, :]
        if ACCUM:
            acc = acc | tl.load(dst, mask=om, other=0).to(tl.int32)
        tl.store(dst, acc.to(tl.uint8), mask=om)

    @triton.jit(do_not_specialize=_GATHER_ARGS,
                do_not_specialize_on_alignment=_GATHER_ARGS)
    def _gather_bits(PARTS, part_stride, src_lo, src_hi, USED, n_used, ROWS, n,
                     P, p_stride, p_lo, j_lo, j_hi,
                     ACCUM: tl.constexpr, BP: tl.constexpr, BW: tl.constexpr):
        # One program: BP of the listed parts (USED) x BW output bytes in
        # [j_lo, j_hi). Bit t of output byte j of part p is p's bit at row
        # ROWS[8 j + t] (0 past n, or when that row's byte is outside the
        # resident window [src_lo, src_hi)). Written to P[p, j - p_lo].
        k = tl.program_id(0) * BP + tl.arange(0, BP)
        km = k < n_used
        p = tl.load(USED + k, mask=km, other=0).to(tl.int64)
        js = j_lo + tl.program_id(1) * BW + tl.arange(0, BW)
        jm = js < j_hi
        js64 = js.to(tl.int64)
        acc = tl.zeros([BP, BW], dtype=tl.int32)
        for t in tl.static_range(8):
            i = js64 * 8 + t
            r = tl.load(ROWS + i, mask=jm & (i < n), other=0).to(tl.int64)
            s = r >> 3
            v = jm & (i < n) & (s >= src_lo) & (s < src_hi)
            b = tl.load(PARTS + p[:, None] * part_stride + (s - src_lo)[None, :],
                        mask=km[:, None] & v[None, :], other=0).to(tl.int32)
            bit = (b >> (7 - (r & 7)).to(tl.int32)[None, :]) & 1
            acc = acc | (bit << (7 - t))
        om = km[:, None] & jm[None, :]
        dst = P + p[:, None] * p_stride + (js64 - p_lo)[None, :]
        if ACCUM:
            acc = acc | tl.load(dst, mask=om, other=0).to(tl.int32)
        tl.store(dst, acc.to(tl.uint8), mask=om)

except Exception as exc:  # no triton, or a version whose API moved
    _text_bits = None
    _gather_bits = None
    _UNAVAILABLE = f"{type(exc).__name__}: {exc}"


def permitted() -> bool:
    return not os.environ.get(ENV)


def kernel_ok(device) -> bool:
    """Whether the kernels may run for tensors on `device`: switched on,
    compiled, not ROCm, and CUDA (or any device under the Triton
    interpreter, which the tests use on CPU)."""
    import torch

    if _text_bits is None or _gather_bits is None or not permitted():
        return False
    if getattr(torch.version, "hip", None) is not None:
        return False
    if os.environ.get("TRITON_INTERPRET") == "1":
        return True
    return device is not None and torch.device(device).type == "cuda"


def decline(reason: str) -> None:
    """Record a slice that took the torch chain although the kernels were on."""
    _DECLINES[reason] = _DECLINES.get(reason, 0) + 1


def disable(exc: BaseException) -> None:
    global _text_bits, _gather_bits, _UNAVAILABLE
    _text_bits = None
    _gather_bits = None
    _UNAVAILABLE = f"{type(exc).__name__}: {exc}"
    logger.warning("text filter bits: the kernel failed (%s); building them with "
                   "torch for the rest of this process", exc)


# -- host-side liveness ---------------------------------------------------------

def block_any(parts: np.ndarray) -> np.ndarray:
    """`(ceil(n_bytes / BLOCK_BYTES), n_parts)` bool, C-contiguous: whether
    each part has a set bit in each block of BLOCK_BYTES bytes (the last
    block may be short). Blocks are the leading axis so that selecting a
    slice's blocks reads whole contiguous rows."""
    n_p, nb = parts.shape
    n_full = nb // BLOCK_BYTES
    out = np.zeros((n_p, -(-nb // BLOCK_BYTES)), dtype=bool)
    if n_full:
        np.any(parts[:, :n_full * BLOCK_BYTES].reshape(n_p, n_full, BLOCK_BYTES),
               axis=2, out=out[:, :n_full])
    if nb > n_full * BLOCK_BYTES:
        np.any(parts[:, n_full * BLOCK_BYTES:], axis=1, out=out[:, n_full])
    return np.ascontiguousarray(out.T)


def _bytes_any(parts: np.ndarray, lo: int, hi: int) -> np.ndarray:
    if hi <= lo:
        return np.zeros(parts.shape[0], dtype=bool)
    return parts[:, lo:hi].any(axis=1)


def slice_part_live(parts: np.ndarray, blk: np.ndarray, a: int, b: int) -> np.ndarray:
    """`(n_parts,)` bool: whether each part has a set bit among bits (rows)
    `a .. b - 1`. Exact."""
    n_p = parts.shape[0]
    if b <= a:
        return np.zeros(n_p, dtype=bool)
    ba, bl = a >> 3, (b - 1) >> 3
    head = 0xFF >> (a & 7)
    tail = (0xFF << (7 - ((b - 1) & 7))) & 0xFF
    if ba == bl:
        return (parts[:, ba] & np.uint8(head & tail)) != 0
    live = ((parts[:, ba] & np.uint8(head)) | (parts[:, bl] & np.uint8(tail))) != 0
    # Whole bytes ba + 1 .. bl - 1: whole blocks from the summary, the rest
    # byte by byte.
    m0, m1 = ba + 1, bl
    k0, k1 = -(-m0 // BLOCK_BYTES), m1 // BLOCK_BYTES
    if k0 < k1:
        live |= blk[k0:k1].any(axis=0)
        live |= _bytes_any(parts, m0, k0 * BLOCK_BYTES)
        live |= _bytes_any(parts, k1 * BLOCK_BYTES, m1)
    else:
        live |= _bytes_any(parts, m0, m1)
    return live


def rows_part_live(parts: np.ndarray, blk: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """`(n_parts,)` bool: whether each part may have a set bit at one of
    `rows`. Never False for a part that has one. Exact when the parts live
    at block level are few enough to check bit by bit (`EXACT_ROWS_BUDGET`),
    else the block-level answer."""
    n_p = parts.shape[0]
    if len(rows) == 0:
        return np.zeros(n_p, dtype=bool)
    byt = rows >> 3
    ks = np.unique(byt // BLOCK_BYTES)
    live = blk[ks].any(axis=0)
    cand = np.flatnonzero(live)
    if 0 < len(cand) and len(cand) * len(rows) <= EXACT_ROWS_BUDGET:
        sel = (np.uint8(1) << (7 - (rows & 7)).astype(np.uint8))
        live[cand] = (parts[np.ix_(cand, byt)] & sel).any(axis=1)
    return live


def combo_liveness(part_live: np.ndarray, or_idx: np.ndarray, combo_group: np.ndarray,
                   and_idx: np.ndarray) -> np.ndarray:
    """`(n_combos,)` bool: False for a combination that is all zero given
    which parts are live (a dead part in its AND list, or no live part in its
    OR group)."""
    g_live = part_live[or_idx].any(axis=1)
    return g_live[combo_group] & part_live[and_idx].all(axis=1)


def used_parts(part_live: np.ndarray, or_idx: np.ndarray, combo_group: np.ndarray,
               and_idx: np.ndarray, c_live: np.ndarray) -> np.ndarray:
    """Sorted ids of the live parts a live combination reads."""
    used = np.zeros(part_live.shape[0], dtype=bool)
    used[or_idx[np.unique(combo_group[c_live])].ravel()] = True
    used[and_idx[c_live].ravel()] = True
    used &= part_live
    return np.flatnonzero(used)


# -- launches -------------------------------------------------------------------

def text_bits_call(parts_win, src_lo: int, src_hi: int, and_idx, or_idx, group, cq,
                   plive, qlist, n_live: int, out, w: int, b0: int, b1: int, off: int,
                   j_lo: int, j_hi: int, accum: bool):
    """`(grid, args, kwargs)` of one `_text_bits` launch: the one place the
    launch is assembled, shared by `launch_combine` and `nova_bf.precompile`
    (which passes shape-only stand-ins)."""
    grid = (-(-int(n_live) // BQ), -(-max(0, int(j_hi) - int(j_lo)) // BW))
    args = (parts_win, int(parts_win.stride(0)), int(src_lo), int(src_hi),
            and_idx, int(and_idx.shape[1]), or_idx, int(or_idx.shape[1]),
            group, cq, plive, qlist, int(n_live), out, int(w), int(b0), int(b1),
            int(off), int(j_lo), int(j_hi))
    kwargs = dict(ACCUM=bool(accum), BQ=BQ, BW=BW, num_warps=NUM_WARPS)
    return grid, args, kwargs


def gather_bits_call(parts_win, src_lo: int, src_hi: int, used, n_used: int, rows, n: int,
                     P, p_lo: int, j_lo: int, j_hi: int, accum: bool):
    """`(grid, args, kwargs)` of one `_gather_bits` launch (see
    `text_bits_call`)."""
    grid = (-(-int(n_used) // BP), -(-max(0, int(j_hi) - int(j_lo)) // BW))
    args = (parts_win, int(parts_win.stride(0)), int(src_lo), int(src_hi), used,
            int(n_used), rows, int(n), P, int(P.stride(0)), int(p_lo), int(j_lo), int(j_hi))
    kwargs = dict(ACCUM=bool(accum), BP=BP, BW=BW, num_warps=NUM_WARPS)
    return grid, args, kwargs


def grid_fits(n_bytes: int) -> bool:
    return -(-int(n_bytes) // BW) <= MAX_GRID_Y


def _go(kernel, call):
    import contextlib

    import torch

    grid, args, kwargs = call
    if grid[0] == 0 or grid[1] == 0:
        return 0
    dev = args[0].device
    with (torch.cuda.device(dev) if dev.type == "cuda" else contextlib.nullcontext()):
        kernel[grid](*args, **kwargs)
    return 1


def launch_combine(*a, **kw) -> int:
    """Launch `_text_bits`; returns the number of launches made (0 or 1)."""
    return _go(_text_bits, text_bits_call(*a, **kw))


def launch_gather(*a, **kw) -> int:
    """Launch `_gather_bits`; returns the number of launches made (0 or 1)."""
    return _go(_gather_bits, gather_bits_call(*a, **kw))


def note_slice(launches: int, n_q: int, n_dead: int, n_zero_filled: int) -> None:
    """Count one slice the kernels built (declined slices are not counted)."""
    global _SLICES, _LAUNCHES, _QUERY_SLICES, _DEAD_QUERY_SLICES, _ZERO_FILLED
    _SLICES += 1
    _LAUNCHES += launches
    _QUERY_SLICES += n_q
    _DEAD_QUERY_SLICES += n_dead
    _ZERO_FILLED += n_zero_filled


def reset_usage() -> None:
    global _LAUNCHES, _SLICES, _QUERY_SLICES, _DEAD_QUERY_SLICES, _ZERO_FILLED
    _LAUNCHES = 0
    _SLICES = 0
    _QUERY_SLICES = 0
    _DEAD_QUERY_SLICES = 0
    _ZERO_FILLED = 0
    _DECLINES.clear()


def usage() -> dict:
    """For the run manifest: whether the kernels were permitted, slices they
    built and their launches, slices that took the torch chain while they
    were permitted (by reason), why they are unavailable, if they are, and
    (query, slice) pairs: built, known to allow no real row (`dead`, what a
    scoring-side skip could save), and left out of the launch as all zero."""
    return {
        "permitted": permitted(),
        "slices": _SLICES,
        "launches": _LAUNCHES,
        "declines": dict(_DECLINES),
        "unavailable": _UNAVAILABLE,
        "query_slices": _QUERY_SLICES,
        "dead_query_slices": _DEAD_QUERY_SLICES,
        "zero_filled_query_slices": _ZERO_FILLED,
    }

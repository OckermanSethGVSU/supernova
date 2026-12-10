"""Host-side liveness for the text bits kernels (`nova_bf.text_bits_triton`),
against brute force on unpacked bits. No kernels run here.

- `slice_part_live` is exact for any bit range, including ranges covering
  whole summary blocks, ranges inside one byte, and block-edge starts/ends;
- `rows_part_live` never drops a live part, and is exact when the bit-level
  check fits its budget;
- `combo_liveness` marks dead exactly the combinations brute force finds
  all-zero from part liveness alone.
"""

from __future__ import annotations

import numpy as np
import pytest

from nova_bf import text_bits_triton as tb

B = tb.BLOCK_BYTES


def _parts(seed, n_p, nb):
    rng = np.random.default_rng(seed)
    parts = np.zeros((n_p, nb), dtype=np.uint8)
    for p in range(n_p):
        k = int(rng.integers(0, 6))            # a few isolated set bits, often none
        bits = rng.integers(0, 8 * nb, k)
        for b in bits:
            parts[p, b >> 3] |= np.uint8(0x80 >> (b & 7))
    return parts


def _unpacked(parts):
    return np.unpackbits(parts, axis=1).astype(bool)


@pytest.mark.parametrize("seed", range(12))
def test_block_any_and_slice_part_live_exact(seed):
    rng = np.random.default_rng(100 + seed)
    nb = int(rng.choice([1, 7, B - 1, B, B + 1, 3 * B + 5, 9 * B]))
    parts = _parts(seed, 40, nb)
    blk = tb.block_any(parts)
    bits = _unpacked(parts)
    want_blk = np.stack([parts[:, k * B:(k + 1) * B].any(axis=1)
                         for k in range(-(-nb // B))], axis=0)     # blocks x parts
    assert np.array_equal(blk, want_blk) and blk.flags.c_contiguous
    edges = sorted({0, 1, 7, 8, 9, 8 * B - 1, 8 * B, 8 * B + 1, 16 * B, 16 * B + 3,
                    8 * nb - 1, 8 * nb} | set(rng.integers(0, 8 * nb + 1, 25).tolist()))
    edges = [e for e in edges if 0 <= e <= 8 * nb]
    for a in edges:
        for b in edges:
            got = tb.slice_part_live(parts, blk, a, b)
            want = bits[:, a:b].any(axis=1) if b > a else np.zeros(len(parts), bool)
            assert np.array_equal(got, want), (nb, a, b)


@pytest.mark.parametrize("seed", range(10))
@pytest.mark.parametrize("budget", [None, 0])
def test_rows_part_live_superset_and_exact(monkeypatch, seed, budget):
    if budget is not None:
        monkeypatch.setattr(tb, "EXACT_ROWS_BUDGET", budget)
    rng = np.random.default_rng(seed)
    nb = int(rng.choice([3, 2 * B + 1, 6 * B]))
    parts = _parts(50 + seed, 60, nb)
    # dense parts too, so whole blocks are live
    parts[:5] = rng.integers(0, 256, (5, nb), dtype=np.uint8)
    blk = tb.block_any(parts)
    bits = _unpacked(parts)
    for _ in range(20):
        rows = rng.integers(0, 8 * nb, int(rng.integers(0, 40))).astype(np.int64)
        got = tb.rows_part_live(parts, blk, rows)
        want = bits[:, rows].any(axis=1) if len(rows) else np.zeros(len(parts), bool)
        assert not (want & ~got).any(), "a live part was marked dead"
        if budget is None:
            assert np.array_equal(got, want)


@pytest.mark.parametrize("seed", range(10))
def test_combo_liveness_and_used_parts(seed):
    rng = np.random.default_rng(seed)
    n_p, n_g, n_c = 12, 7, 15
    live = rng.random(n_p) < 0.5
    live[0], live[1] = True, False                 # ONES live, ZERO dead
    or_idx = rng.integers(0, n_p, (n_g, 3))
    and_idx = rng.integers(0, n_p, (n_c, 2))
    group = rng.integers(0, n_g, n_c)
    got = tb.combo_liveness(live, or_idx, group, and_idx)
    for c in range(n_c):
        want = any(live[p] for p in or_idx[group[c]]) and all(live[p] for p in and_idx[c])
        assert got[c] == want
    used = set(tb.used_parts(live, or_idx, group, and_idx, got).tolist())
    want_used = {int(p) for c in np.flatnonzero(got)
                 for p in list(or_idx[group[c]]) + list(and_idx[c]) if live[p]}
    assert used == want_used


def test_index_tensors_are_int64_whatever_the_input():
    """The kernels form `p * part_stride`, `c * n_and` and `g * n_or` from
    values loaded out of the index tensors, so those must be int64 for the
    products to be int64 (a whole-resident table can pass 2^31 bytes). The
    TextPart owns that: int32 inputs, narrowing, any device key."""
    torch = pytest.importorskip("torch")
    from nova_bf.filters import TextPart

    parts = np.zeros((4, 3), dtype=np.uint8)
    parts[0] = 0xFF
    i32 = np.int32
    cm = TextPart(parts, 24, np.array([[0], [2]], dtype=i32), np.array([[3], [0]], dtype=i32),
                  np.array([0, 1], dtype=i32), np.array([1, 0, 1], dtype=i32))
    for m in (cm, cm[np.array([2, 0])], cm[1:]):
        for a in (m.and_idx, m.or_idx, m.combo_group, m.combo_of_query):
            assert a.dtype == np.int64 and a.flags.c_contiguous
        for t in m.device_index("cpu"):
            assert t.dtype is torch.int64 and t.is_contiguous()

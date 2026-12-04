"""`nova_bf.precompile`: planned kernel versions match the ones the real
launches ask for, the plan asks the scan's own gates, the setup phase's
parallel compile never leaves a failed placeholder behind, and the compile
watcher counts, reports and (in strict mode) refuses compiles in the scan.

CPU only: the real launch wrappers run on CPU tensors with each kernel replaced
by a recorder, so nothing compiles or launches.
"""

from __future__ import annotations

import contextlib
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")

from nova_bf import merge_triton as mt  # noqa: E402
from nova_bf import multivector_kernels as mk  # noqa: E402
from nova_bf import precompile as pc  # noqa: E402
from nova_bf import sparse_block_skip as sb  # noqa: E402
from nova_bf import sparse_posting_triton as sp  # noqa: E402
from nova_bf import tile_rescore as tr  # noqa: E402
from nova_bf import topk_triton as tk  # noqa: E402
from nova_bf import twopass as tp  # noqa: E402

CPU = torch.device("cpu")


class Recorder:
    """Stands in for a JITFunction: records each launch's (grid, args,
    kwargs) instead of compiling or running anything."""

    def __init__(self, kernel):
        self.fn = kernel.fn
        self.params = kernel.params
        self.calls = []

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            self.calls.append(pc.WarmItem("recorded", self, grid, args, kwargs))
        return launch


def keys(items):
    return {pc.item_key(it) for it in items}


def recorded_keys(rec):
    return keys(rec.calls)


def planned_keys(plan, label=None):
    return keys([it for it in pc.plan_items(plan) if label is None or it.label == label])


@pytest.fixture
def record(monkeypatch):
    def _record(module, name):
        rec = Recorder(getattr(module, name))
        monkeypatch.setattr(module, name, rec)
        return rec
    return _record


# ---------------------------------------------------------------------------
# Triton's specialization rules, as precompile models them
# ---------------------------------------------------------------------------

def test_int_rules_match_tritons_own_specialization():
    """The fallback rules (used without Triton) agree with Triton's."""
    from triton.backends.compiler import BaseBackend
    from triton.runtime.jit import native_specialize_impl

    for v in (1, 0, 2, 15, 16, 17, 1000, 1008, 8192, 2 ** 31 - 1, 2 ** 31, 2 ** 33, -1, -16):
        assert pc.int_class(v) == tuple(native_specialize_impl(BaseBackend, v, False, True, True)), v


def test_spectensor_specializes_like_the_tensor_it_stands_for():
    t = torch.empty(64, dtype=torch.float32)
    assert pc.arg_spec(pc.SpecTensor(torch.float32, (64,))) == pc.arg_spec(t)
    assert pc.arg_spec(pc.SpecTensor(torch.float32, (63,), aligned=False)) == pc.arg_spec(t[1:])
    assert pc.arg_spec(pc.SpecTensor(torch.float32, (60,))) == pc.arg_spec(t[4:])
    for dt in (torch.int64, torch.int32, torch.int8, torch.uint8, torch.float16):
        assert pc.arg_spec(pc.SpecTensor(dt, (3,))) == pc.arg_spec(torch.empty(3, dtype=dt))
    assert pc.arg_spec(None) == ("constexpr", None)


def test_spectensor_strides_follow_torch():
    for shape in ((7,), (3, 5), (2, 3, 4), (1, 9)):
        assert pc.SpecTensor(torch.float32, shape).stride() == torch.empty(shape).stride()
    s = pc.SpecTensor(torch.int64, (9,))
    assert s.unsqueeze(0).shape == (1, 9) and s.unsqueeze(0).stride(1) == 1
    assert pc.SpecTensor(torch.float32, (4, 4), strides=(8, 1)).contiguous().stride() == (4, 1)


# ---------------------------------------------------------------------------
# (a) the planned versions are the ones the real launches ask for
# ---------------------------------------------------------------------------

def _dense_plan(widths, n_q, k=8, metric="cosine", twopass=False, tiles=False, d=32,
                batch=64, prune=True, members=1):
    """A dense plan as `compute._precompile_plan` builds it for one score
    group (`members` searches reading one matrix)."""
    sip = metric == "cosine"
    pack = {(sip, sip, 0, True)}
    if twopass:
        pack.add((sip, False, 0, True))
        if members > 1:
            pack.add((sip, False, None, True))
    facts = [pc.SearchFacts("dense", metric, k, cos_scale=sip, n_q=n_q,
                            pack=sorted(pack, key=repr))]
    return pc.RunPlan(
        facts, device=CPU, batch={"dense": batch},
        widths={"dense": None if widths is None else set(widths)}, dim={"dense": d},
        prune=prune, tiles=tiles,
        tp_groups=[{"metric": metric, "sip": sip, "rows": n_q}] if twopass else [])


@pytest.mark.parametrize("n_cols", [64, 40, 33, 17])
def test_topk_launches_are_planned(record, n_cols):
    """Full and tail slices; one-pass (corpus norm fused) and two-pass (not);
    pruned (the default) and unpruned (NOVA_BF_NO_PRUNE)."""
    rec = record(tk, "_cutfill")
    n_q, k = 6, 8
    scores = torch.randn(n_q, n_cols)
    ordinal = torch.arange(n_cols, dtype=torch.int64)
    enc = torch.arange(n_cols, dtype=torch.int64) + 100
    scale = torch.rand(n_q) + 0.5
    cscale = torch.rand(n_cols) + 0.5
    thr = torch.full((n_q,), -(2 ** 62), dtype=torch.int64)
    for cs in (cscale, None):
        tk.topk(scores, ordinal, k, scale, thr, enc, cscale=cs)
    pruned = recorded_keys(rec)
    rec.calls.clear()
    tk.topk(scores, ordinal, k, scale, None, enc, cscale=cscale)
    unpruned = recorded_keys(rec)
    assert len(pruned) == 2 and len(unpruned) == 1
    assert pruned <= planned_keys(_dense_plan({64, n_cols}, n_q, k=k, twopass=True), "topk")
    assert unpruned <= planned_keys(_dense_plan({64, n_cols}, n_q, k=k, prune=False), "topk")
    # pruning on: unpruned versions are never planned (and the reverse)
    assert not unpruned & planned_keys(_dense_plan({64, n_cols}, n_q, k=k), "topk")
    assert not pruned & planned_keys(_dense_plan({64, n_cols}, n_q, k=k, prune=False), "topk")


def test_topk_with_a_block_skip_mask_is_planned(record):
    rec = record(tk, "_cutfill")
    n_q, k, n_cols, sub = 5, 8, 40, 16
    n_sub = -(-n_cols // sub)
    lmask = SimpleNamespace(sub=sub, klive=torch.ones(n_q, n_sub, dtype=torch.int8),
                            rowany=torch.ones(n_q, dtype=torch.int8), n_rows=n_cols,
                            note_masked=lambda: None)
    tk.topk(torch.randn(n_q, n_cols), torch.arange(n_cols, dtype=torch.int64), k,
            None, torch.full((n_q,), -(2 ** 62), dtype=torch.int64),
            torch.arange(n_cols, dtype=torch.int64), lmask=lmask)
    plan = _sparse_plan(n_q, {n_cols}, 50, block_skip=True, sub=sub, k=k)
    assert recorded_keys(rec) <= planned_keys(plan, "topk")


def test_fold_launches_are_planned(record, monkeypatch):
    """A top-k part (width k, 2-D ids), one narrow part (1-D row ids) and
    several narrow parts concatenated (2-D), pruned and not."""
    rec = record(mt, "_fold")
    # `fold` enters the tensors' CUDA device; nothing runs here, so skip that.
    monkeypatch.setattr(torch.cuda, "device", lambda d: contextlib.nullcontext())
    n_q, k = 6, 20
    state_k = torch.zeros(n_q, k, dtype=torch.int64)
    state_e = torch.zeros(n_q, k, dtype=torch.int64)
    live = torch.ones(n_q, dtype=torch.uint8)
    thr = torch.zeros(n_q, dtype=torch.int64)
    # widths chosen so each lands in a different compiled version
    parts = ((k, torch.zeros(n_q, k, dtype=torch.int64)),
             (3, torch.zeros(3, dtype=torch.int64)),
             (16, torch.zeros(n_q, 16, dtype=torch.int64)))
    for w, pe in parts:
        mt.fold(state_k, state_e, torch.zeros(n_q, w, dtype=torch.int64), pe, k, live, thr)
    pruned = recorded_keys(rec)
    rec.calls.clear()
    for w, pe in parts:
        mt.fold(state_k, state_e, torch.zeros(n_q, w, dtype=torch.int64), pe, k)
    unpruned = recorded_keys(rec)
    assert len(pruned) == 3 and len(unpruned) == 3
    assert pruned <= planned_keys(_dense_plan({64}, n_q, k=k), "fold")
    assert unpruned <= planned_keys(_dense_plan({64}, n_q, k=k, prune=False), "fold")
    assert not unpruned & planned_keys(_dense_plan({64}, n_q, k=k), "fold")


def _sparse_inputs(n_q=4, n_rows=40, vocab=30, seed=0):
    g = torch.Generator().manual_seed(seed)
    q = (torch.rand(n_q, vocab, generator=g) < 0.3) * (torch.rand(n_q, vocab, generator=g) + 0.1)
    c = (torch.rand(n_rows, vocab, generator=g) < 0.2) * (torch.rand(n_rows, vocab, generator=g) + 0.1)
    q_csr = q.to_sparse_csr()
    q_csr = torch.sparse_csr_tensor(q_csr.crow_indices().to(torch.int64),
                                    q_csr.col_indices().to(torch.int64),
                                    q_csr.values().float(), q_csr.shape)
    return q_csr, c.float().to_sparse_csr()


def _sparse_plan(n_q, widths, vocab, block_skip=False, sub=64, k=8, elide=True):
    return pc.RunPlan([pc.SearchFacts("sparse", "dot", k, n_q=n_q)], device=CPU,
                      batch={"sparse": 64}, widths={"sparse": set(widths)},
                      sparse_q={"crow": torch.int64, "col": torch.int64,
                                "values": torch.float32, "vocab": vocab},
                      block_skip=block_skip, block_skip_sub=sub, block_skip_elide=elide)


@pytest.mark.parametrize("n_rows", [40, 64, 17])
def test_sparse_posting_launches_are_planned(record, n_rows):
    recs = [record(sp, n) for n in ("_posting_scores", "_posting_scores_blocked",
                                    "_posting_scores_hot")]
    q_csr, Cb = _sparse_inputs(n_rows=n_rows)
    ptr, prow, pval = sp.corpus_postings(Cb)
    # the corpus side is float32 weights and int32 rows on every decode path
    assert pval.dtype is torch.float32 and prow.dtype is torch.int32
    out = torch.empty(q_csr.shape[0], n_rows)
    bptr = sp.block_ptr(ptr, prow, int(Cb.shape[1]), n_rows, sp.DOC_BLOCK)
    hotidx, n_hot = sp.hot_plan(q_csr)
    table = sp.hot_table(ptr, prow, pval, hotidx, n_hot, n_rows, int(Cb.shape[1]))
    assert table.dtype is torch.float32
    sp._launch(q_csr, ptr, prow, pval, n_rows, out, bptr, None)
    sp._launch(q_csr, ptr, prow, pval, n_rows, out, bptr, (hotidx, table))
    got = set().union(*(recorded_keys(r) for r in recs))
    assert len(got) == 2
    plan = _sparse_plan(int(q_csr.shape[0]), {n_rows}, int(Cb.shape[1]))
    assert got <= planned_keys(plan, "sparse-posting")


@pytest.mark.parametrize("elide", [True, False])
def test_block_skip_launches_are_planned(record, elide):
    rbm, rbd, rps = (record(sb, n) for n in ("_block_max", "_bound",
                                              "_posting_scores_hot_skip"))
    sub, n_rows = 16, 40
    q_csr, Cb = _sparse_inputs(n_rows=n_rows)
    n_q = int(q_csr.shape[0])
    ptr, prow, pval = sp.corpus_postings(Cb)
    hotidx, n_hot = sp.hot_plan(q_csr)
    table = sp.hot_table(ptr, prow, pval, hotidx, n_hot, n_rows, int(Cb.shape[1]))
    bm = sb.build_bm(q_csr, ptr, prow, pval, (hotidx, table), n_rows, sub)
    n_sub = -(-n_rows // sub)
    sb.run_bound(q_csr, bm, n_sub, torch.zeros(n_q, dtype=torch.int64))
    out = torch.empty(n_q, n_rows)
    bptr = sp.block_ptr(ptr, prow, int(Cb.shape[1]), n_rows, sp.DOC_BLOCK)
    ctx = SimpleNamespace(klive=torch.ones(n_q, n_sub, dtype=torch.int8), n_sub=n_sub,
                          sub=sub, elided=elide)
    sb.launch(q_csr, prow, pval, n_rows, out, (hotidx, table), bptr, ctx)
    plan = _sparse_plan(n_q, {n_rows}, int(Cb.shape[1]), block_skip=True, sub=sub,
                        elide=elide)
    for rec, label in ((rbm, "block-max"), (rbd, "block-bound"), (rps, "block-skip-posting")):
        assert rec.calls, label
        assert recorded_keys(rec) <= planned_keys(plan, label), label
    # one elision setting per run: the other one's kernel is not planned
    other = _sparse_plan(n_q, {n_rows}, int(Cb.shape[1]), block_skip=True, sub=sub,
                         elide=not elide)
    assert not recorded_keys(rps) & planned_keys(other, "block-skip-posting")


def test_block_skip_elision_is_one_setting_per_run(monkeypatch):
    monkeypatch.setattr(sb, "_ELIDE", True)
    monkeypatch.setattr(sb, "_MODE", "on")
    assert sb.elides()
    monkeypatch.setattr(sb, "_MODE", "overhead")
    assert not sb.elides()
    monkeypatch.setattr(sb, "_MODE", "on")
    monkeypatch.setattr(sb, "_ELIDE", False)
    assert not sb.elides()


@pytest.mark.parametrize("metric,sip", [("cosine", True), ("cosine", False), ("dot", False)])
def test_tile_rescore_launches_are_planned(record, monkeypatch, metric, sip):
    """Only the norm divides the scan uses (`tile_rescore.norm_flags`) are planned."""
    rec = record(tr, "_tile_rescore")
    monkeypatch.setattr(tr, "_kernel_ok", lambda *a: True)
    monkeypatch.setattr(tr, "_self_check", lambda *a: None)
    n_q, d, n_rows = 9, 32, 40
    cfg = tp.fuse_config(pc.SpecTensor(torch.float16, (1, d)),
                         pc.SpecTensor(torch.float16, (1, d)))
    width = cfg[1]
    n_tiles = -(-n_rows // width)
    Q, C = torch.randn(n_q, d), torch.randn(n_rows, d)
    tile_live = torch.ones(n_tiles, n_q, dtype=torch.bool)
    has_cn, has_qn = tr.norm_flags(metric, sip)
    tr.rescore(Q, C, torch.arange(n_q), tile_live, width,
               torch.rand(n_rows) + 1 if has_cn else None,
               torch.rand(n_q) + 1 if has_qn else None)
    plan = _dense_plan({n_rows}, n_q, d=d, twopass=True, tiles=True, metric=metric)
    plan.tp_groups[0]["sip"] = sip
    planned = planned_keys(plan, "tile-rescore")
    assert recorded_keys(rec) <= planned and len(planned) == 1


def test_tile_rescore_norm_flags():
    assert tr.norm_flags("cosine", True) == (True, False)
    assert tr.norm_flags("cosine", False) == (True, True)
    assert tr.norm_flags("dot", True) == (False, False)


def _same_key(kernel, call_real, call_spec):
    g1, a1, k1 = call_real
    g2, a2, k2 = call_spec
    return (pc.item_key(pc.WarmItem("", kernel, g1, a1, k1))
            == pc.item_key(pc.WarmItem("", kernel, g2, a2, k2)))


def test_pass_one_builder_reads_only_metadata_and_is_planned():
    M, N, d = 9000, 40, 32
    Qh, Ch = torch.zeros(M, d, dtype=torch.float16), torch.zeros(N, d, dtype=torch.float16)
    cfg = tp.fuse_config(Qh, Ch)
    n_tiles = -(-N // cfg[1])
    real = tp.gemm_rowmax_call(Qh, Ch, torch.ones(N), torch.empty(n_tiles, M), cfg)
    spec = tp.gemm_rowmax_call(pc.SpecTensor(torch.float16, (M, d)),
                               pc.SpecTensor(torch.float16, (N, d)),
                               pc.SpecTensor(torch.float32, (N,)),
                               pc.SpecTensor(torch.float32, (n_tiles, M)), cfg)
    assert _same_key(tp._gemm_rowmax, real, spec)
    plan = _dense_plan({N}, M, d=d, twopass=True)
    assert pc.item_key(pc.WarmItem("", tp._gemm_rowmax, *real)) in planned_keys(plan, "pass-one")
    # the accumulation probe's 128 x 128 shape is planned too
    probe = tp.gemm_rowmax_call(torch.zeros(128, d, dtype=torch.float16),
                                torch.zeros(128, d, dtype=torch.float16), torch.ones(128),
                                torch.empty(-(-128 // cfg[1]), 128), cfg)
    assert pc.item_key(pc.WarmItem("", tp._gemm_rowmax, *probe)) in planned_keys(plan, "pass-one")


def test_mv_builders_read_only_metadata_and_are_planned():
    plan = pc.RunPlan([pc.SearchFacts("multivector", "dot", 8, n_q=4)], device=CPU,
                      batch={"multivector": 5}, widths={"multivector": None},
                      mv={"reduce": True, "fp16": True, "dim": 32, "docs_per_slice": 5,
                          "similarity_dtypes": (torch.float32,)})
    planned = planned_keys(plan)
    out = torch.empty(10, 7)
    for qs in (0, 3):     # an output row block that starts unaligned
        real = mk.ragged_reduce_call(torch.zeros(20, 30), torch.zeros(11, dtype=torch.int64),
                                     torch.zeros(8, dtype=torch.int64), out[qs:qs + 4],
                                     query_start=qs, query_token_base=0, n_queries=4)
        assert pc.item_key(pc.WarmItem("", mk._fused_ragged_reduce_kernel, *real)) in planned
    for M, n_docs in ((1, 1), (20, 7), (32, 16), (128, 1)):
        real = mk.gemm_ragged_call(torch.zeros(M, 32, dtype=torch.float16),
                                   torch.zeros(50, 32, dtype=torch.float16),
                                   torch.zeros(n_docs + 1, dtype=torch.int64),
                                   torch.empty(M, n_docs))
        assert pc.item_key(pc.WarmItem("", mk._gemm_ragged_maxsim, *real)) in planned, (M, n_docs)


def test_multivector_top_k_is_planned_when_slices_are_wider_than_k(record):
    """A multivector slice of more than k documents goes through the packed
    top-k; planned up to the run's documents per slice, not planned when a
    slice can never exceed k."""
    rec = record(tk, "_cutfill")
    n_q, k = 6, 8
    for n in (9, 20, 32):
        tk.topk(torch.randn(n_q, n), torch.arange(n, dtype=torch.int64), k, None,
                torch.zeros(n_q, dtype=torch.int64), torch.arange(n, dtype=torch.int64))
    mv = {"reduce": False, "fp16": False, "dim": 16, "docs_per_slice": 32}
    plan = pc.RunPlan([pc.SearchFacts("multivector", "dot", k, n_q=n_q)], device=CPU,
                      batch={"multivector": 32}, widths={"multivector": None}, mv=mv)
    assert recorded_keys(rec) <= planned_keys(plan, "topk")
    plan.mv = {**mv, "docs_per_slice": k}
    assert not planned_keys(plan, "topk")


def test_two_pass_score_row_blocks_that_start_unaligned_are_planned(record):
    """Searches sharing one score group read row blocks `plan.scores[lo:hi]`
    of one matrix; a block can start unaligned only when a row is not a
    multiple of 16 bytes."""
    rec = record(tk, "_cutfill")
    n_q, k, n = 9, 8, 33
    shared = torch.randn(3 * n_q, n)
    for lo in (0, n_q):
        block = shared[lo:lo + n_q]
        tk.topk(block, torch.arange(n, dtype=torch.int64), k, torch.rand(n_q) + 1,
                torch.zeros(n_q, dtype=torch.int64), torch.arange(n, dtype=torch.int64))
    assert len(recorded_keys(rec)) == 2        # aligned and unaligned starts differ
    plan = _dense_plan({n}, n_q, k=k, twopass=True, members=2)
    assert recorded_keys(rec) <= planned_keys(plan, "topk")
    one = _dense_plan({n}, n_q, k=k, twopass=True, members=1)
    assert not recorded_keys(rec) <= planned_keys(one, "topk")
    # with rows of 16-byte multiples (n % 4 == 0) every block is aligned
    four = _dense_plan({32}, n_q, k=k, twopass=True, members=2)
    assert all(arg_al == "D" for key in planned_keys(four, "topk")
               for arg_al in [key[1][0][1]])


@pytest.mark.parametrize("n_full", [1, 7, 100, 2047, 9000])
def test_unpadded_two_pass_heights_are_planned(record, monkeypatch, n_full):
    """Unpadded pass two hands the packer a compact score matrix of exactly
    the live rows; each member reads its row block of it. Every live count
    and split the scan can produce (a block of one row, a row count of 1 or
    not a multiple of 16, a block starting at any row) asks for a version in
    the run's real plan (`compute._precompile_plan`, two cosine searches on
    one query matrix), and pass one is planned at the full query height,
    small ones included."""
    monkeypatch.setenv("NOVA_BF_TWOPASS_ON_CPU", "1")
    monkeypatch.setenv("NOVA_BF_TWOPASS_RESCORE", "slice")
    monkeypatch.delenv("NOVA_BF_NO_PRUNE", raising=False)
    monkeypatch.delenv("NOVA_BF_FUSE_AUTOTUNE", raising=False)
    if not tp.enabled():
        pytest.skip("two-pass is disabled in this environment")
    k, d = 8, 64
    Q, qn = torch.randn(n_full, d), torch.rand(n_full) + 1
    plan = _plan_for([_spec(k=k), _spec(k=k)], [Q, Q], [qn, qn], monkeypatch)
    assert plan.tp_groups == [{"metric": "cosine", "sip": True, "rows": n_full}]
    assert not plan.tiles

    rec = record(tk, "_cutfill")
    for n in (33, 40):                       # rows of 16-byte multiples or not
        for n_live in sorted({1, 2, 7, 15, 16, 17, n_full - 1, n_full} - {0}):
            if n_live > n_full:
                continue
            compact = torch.randn(n_live, n)
            cuts = sorted({0, n_live // 3, n_live})
            for lo, hi in zip(cuts, cuts[1:]):
                if hi <= lo:
                    continue
                dst = torch.arange(lo, hi)
                tk.topk(compact[lo:hi], torch.arange(n, dtype=torch.int64), k,
                        qn.index_select(0, dst),
                        torch.zeros(n_full, dtype=torch.int64).index_select(0, dst),
                        torch.arange(n, dtype=torch.int64))
    assert rec.calls
    assert recorded_keys(rec) <= planned_keys(plan, "topk")

    # Pass one at the full height: the fused kernel where it launches,
    # otherwise the unfused row max of the materialized Gram.
    N = 40
    Qh = torch.zeros(n_full, d, dtype=torch.float16)
    Ch = torch.zeros(N, d, dtype=torch.float16)
    cfg = tp.fuse_config(Qh, Ch)
    if tp.fused_launches(n_full, N, d, cfg):
        real = tp.gemm_rowmax_call(Qh, Ch, torch.ones(N),
                                   torch.empty(-(-N // cfg[1]), n_full), cfg)
        want, label = pc.WarmItem("", tp._gemm_rowmax, *real), "pass-one"
    else:
        real = tp.rowmax_scaled_call(torch.zeros(n_full, N, dtype=torch.float16),
                                     torch.ones(N), torch.empty(n_full))
        want, label = pc.WarmItem("", tp._rowmax_scaled, *real), "pass-one-unfused"
    assert pc.item_key(want) in planned_keys(plan, label), (n_full, label)


def test_pass_one_plans_the_unfused_row_max_only_where_the_fused_kernel_declines(monkeypatch):
    M, N, d = 9000, 40, 32
    planned = planned_keys(_dense_plan({N}, M, d=d, twopass=True), "pass-one-unfused")
    assert not planned                               # the fused kernel launches
    monkeypatch.setattr(tp, "fused_launches", lambda *a: False)
    plan = _dense_plan({N}, M, d=d, twopass=True)
    planned = planned_keys(plan, "pass-one-unfused")
    real = tp.rowmax_scaled_call(torch.zeros(M, N, dtype=torch.float16), torch.ones(N),
                                 torch.empty(M))
    assert keys([pc.WarmItem("", tp._rowmax_scaled, *real)]) == planned
    plan.gram_fp32 = True                            # NOVA_BF_TWOPASS_FP32_OUT
    real32 = tp.rowmax_scaled_call(torch.zeros(M, N), torch.ones(N), torch.empty(M))
    assert pc.item_key(pc.WarmItem("", tp._rowmax_scaled, *real32)) in planned_keys(
        plan, "pass-one-unfused")
    plan.tiles = True                                # tiles mode never takes it
    assert not planned_keys(plan, "pass-one-unfused")


def test_autotune_plans_no_pass_one_and_does_not_break_the_plan(monkeypatch):
    monkeypatch.setenv("NOVA_BF_FUSE_AUTOTUNE", "1")
    plan = _dense_plan(None, 9000, d=32, twopass=True, tiles=True)
    labels = {it.label for it in pc.plan_items(plan)}
    assert labels == {"topk", "fold"}


# ---------------------------------------------------------------------------
# (b) the plan: every width up to the slice size, and the scan's own gates
# ---------------------------------------------------------------------------

def test_open_widths_cover_every_width_class(monkeypatch):
    """With the widths left open every width up to the batch is considered, so
    a tail slice or a filtered slice of any surviving-row count is covered."""
    plan = _dense_plan(None, 6, k=8, batch=64)
    planned = planned_keys(plan, "topk")
    rec = Recorder(tk._cutfill)
    monkeypatch.setattr(tk, "_cutfill", rec)
    for n in range(9, 65):
        tk.topk(torch.randn(6, n), torch.arange(n, dtype=torch.int64), 8,
                torch.rand(6) + 1, torch.zeros(6, dtype=torch.int64),
                torch.arange(n, dtype=torch.int64), cscale=torch.rand(n) + 1)
    assert recorded_keys(rec) <= planned


def test_width_candidates():
    assert pc._width_candidates({3, 9, 70}, 64, lo=5) == [9, 70]
    assert pc._width_candidates({3, 9, 70}, 64, lo=5, hi=64) == [9]
    assert pc._width_candidates(None, 6, lo=2) == [2, 3, 4, 5, 6]
    assert pc._width_candidates(None, None, lo=7, hi=9) == [7, 8, 9]
    assert pc._width_candidates(None, 100, lo=7, hi=9) == [7, 8, 9]


def _cfg(two_pass="auto"):
    return SimpleNamespace(params=SimpleNamespace(
        multivector_kernel="auto", multivector_prune="fp16", two_pass=two_pass))


def _plan_for(specs, Qs, q_norms, monkeypatch, two_pass="auto", spec_thr=None):
    from nova_bf.compute import _precompile_plan
    cos = [q_norms[i] if s.vector_type == "dense" and s.metric == "cosine" else None
           for i, s in enumerate(specs)]
    return _precompile_plan(specs, Qs, [None] * len(specs), int(Qs[0].shape[0]),
                            {s.vector_type: 64 for s in specs}, cfg=_cfg(two_pass),
                            device=CPU, mv_docs_per_slice=None, spec_q_norms=q_norms,
                            spec_qsel=[None] * len(specs), spec_cos_scale=cos,
                            spec_thr=spec_thr)


def _spec(metric="cosine", vt="dense", k=8, filt=None):
    return SimpleNamespace(vector_type=vt, metric=metric, k=k, filter=filt, name=metric)


def test_plan_asks_the_scans_two_pass_gate(monkeypatch):
    """Two-pass is planned exactly when `_twopass_group_plan` (the scan's own
    gate) admits a group: `two_pass: auto`, pruning on, no TF32, every score
    group eligible under a shared Gram, and in `slice-padded` mode at least
    `PADDED_MIN_QUERY_ROWS` query rows."""
    monkeypatch.setenv("NOVA_BF_TWOPASS_ON_CPU", "1")
    monkeypatch.delenv("NOVA_BF_NO_PRUNE", raising=False)
    monkeypatch.delenv("NOVA_BF_TWOPASS_RESCORE", raising=False)
    n = 64
    Q = torch.zeros(n, 4)
    qn = torch.ones(n)
    plan = _plan_for([_spec()], [Q], [qn], monkeypatch)
    assert plan.tp_groups == ([{"metric": "cosine", "sip": True, "rows": n}]
                              if tp.enabled() else [])
    if not tp.enabled():
        pytest.skip("two-pass is disabled in this environment")
    assert sorted(plan.searches[0].pack, key=repr) == [(True, False, 0, True),
                                                       (True, True, 0, True)]
    assert not _plan_for([_spec()], [Q], [qn], monkeypatch, two_pass="off").tp_groups
    # Any query height in the unpadded modes, down to one row.
    for mode in ("slice", "tiles"):
        monkeypatch.setenv("NOVA_BF_TWOPASS_RESCORE", mode)
        one = _plan_for([_spec()], [torch.zeros(1, 4)], [torch.ones(1)], monkeypatch)
        assert one.tp_groups == [{"metric": "cosine", "sip": True, "rows": 1}], mode
        assert one.tiles == (mode == "tiles")
    # `slice-padded` scores a group below its query floor in one pass.
    monkeypatch.setenv("NOVA_BF_TWOPASS_RESCORE", "slice-padded")
    assert not _plan_for([_spec()], [Q], [qn], monkeypatch).tp_groups
    monkeypatch.setattr(tp, "PADDED_MIN_QUERY_ROWS", n)
    assert _plan_for([_spec()], [Q], [qn], monkeypatch).tp_groups
    monkeypatch.delenv("NOVA_BF_TWOPASS_RESCORE")
    monkeypatch.setenv("NOVA_BF_NO_PRUNE", "1")
    p = _plan_for([_spec()], [Q], [qn], monkeypatch)
    assert not p.tp_groups and not p.prune
    monkeypatch.delenv("NOVA_BF_NO_PRUNE")
    # two searches on one matrix: row blocks may start unaligned
    p = _plan_for([_spec(), _spec()], [Q, Q], [qn, qn], monkeypatch)
    assert (True, False, None, True) in p.searches[0].pack
    # a shared Gram with a group that cannot prune (euclidean) refuses two-pass
    p = _plan_for([_spec(), _spec("euclidean")], [Q, Q], [qn, None], monkeypatch)
    assert not p.tp_groups


def test_plan_honours_tf32(monkeypatch):
    monkeypatch.setenv("NOVA_BF_TWOPASS_ON_CPU", "1")
    n = 64
    Q, qn = torch.zeros(n, 4), torch.ones(n)
    old = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = True
        from nova_bf.compute import _precompile_plan
        dev = "cuda"   # the TF32 refusal applies on CUDA only
        p = _precompile_plan([_spec()], [Q], [None], n, {"dense": 64}, cfg=_cfg(),
                             device=dev, mv_docs_per_slice=None, spec_q_norms=[qn],
                             spec_qsel=[None], spec_cos_scale=[qn], spec_thr=None)
        assert not p.tp_groups
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old


def test_plan_asks_the_scans_block_skip_gate(monkeypatch):
    monkeypatch.setattr(sb, "_MODE", "on")
    monkeypatch.setattr(sb, "_OFF", None)
    Q = torch.zeros(10, 50)
    assert _plan_for([_spec("dot", "sparse")], [Q], [None], monkeypatch).block_skip
    assert not _plan_for([_spec("cosine", "sparse")], [Q], [torch.ones(10)],
                         monkeypatch).block_skip
    monkeypatch.setenv("NOVA_BF_NO_PRUNE", "1")
    assert not _plan_for([_spec("dot", "sparse")], [Q], [None], monkeypatch).block_skip


# ---------------------------------------------------------------------------
# (c) the parallel compile never leaves a failed placeholder in a cache
# ---------------------------------------------------------------------------

class _FakeFuture:
    """Triton 3.9's FutureKernel: resolves its compile once, removing its
    placeholder from the kernel cache if the compile failed."""

    def __init__(self, fin, clean, fut):
        self.fin, self.clean, self.future, self.kernel = fin, clean, fut, None

    def result(self, ignore_errors=False):
        if self.kernel is not None:
            return self.kernel
        try:
            k = self.future.result()
        except Exception:
            self.clean(self)
            self.future = None
            if ignore_errors:
                return None
            raise
        self.fin(k)
        self.future = None
        self.kernel = k
        return k


_FakeFuture.__name__ = "FutureKernel"
_ACTIVE: list = []


class _FakeAsyncMode:
    """Triton 3.9's AsyncCompileMode, including that `__exit__` stops at the
    first failed compile unless errors are deferred."""

    def __init__(self, executor, *, ignore_errors=False):
        self.ex, self.ignore, self.futs = executor, ignore_errors, {}

    def submit(self, key, compile_fn, finalize_fn, cleanup_fn):
        f = self.ex.submit(compile_fn)
        fk = _FakeFuture(finalize_fn, cleanup_fn, f)
        self.futs[key] = fk
        return fk

    def __enter__(self):
        _ACTIVE.append(self)
        return self

    def __exit__(self, *exc):
        _ACTIVE.pop()
        for fk in self.futs.values():
            fk.result(self.ignore)


class _FakeKernel:
    """A JITFunction whose warmup compiles (or fails) one key, through the
    active parallel-compile mode when there is one."""

    def __init__(self, failing):
        self.failing = set(failing)
        self.cache = {}
        self.device_caches = {0: (self.cache, None, None, None, None)}
        self.compiles = []

    def warmup(self, key, grid=None, **kw):
        if key in self.cache:
            return self.cache[key]
        import time

        def comp():
            time.sleep(0.01 * (len(self.compiles) % 3))
            self.compiles.append(key)
            if key in self.failing:
                raise RuntimeError(f"fail {key}")
            return f"K{key}"

        if _ACTIVE:
            def fin(k):
                self.cache[key] = k

            def clean(fk):
                if self.cache.get(key) is fk:
                    del self.cache[key]
            self.cache[key] = _ACTIVE[-1].submit(key, comp, fin, clean)
            return self.cache[key]
        k = comp()
        self.cache[key] = k
        return k


def test_parallel_compile_failures_leave_no_placeholder(monkeypatch):
    """Two failing compiles among good ones: every good version is cached,
    every failure is named once, and no placeholder of a failed compile is
    left for the scan to trip on."""
    monkeypatch.setenv(pc.WORKERS_ENV, "4")
    k = _FakeKernel(failing={"a", "b"})
    items = [pc.WarmItem(n, k, (1,), (n,), {}) for n in ("a", "b", "c", "d")]
    n_fail, fails = pc._compile(items, CPU, _FakeAsyncMode)
    assert n_fail == 2 and sorted(f.split(":")[0] for f in fails) == ["a", "b"]
    assert set(k.cache) == {"c", "d"}
    assert all(not hasattr(v, "result") for v in k.cache.values())


def test_a_leftover_unfinished_placeholder_is_dropped():
    k = _FakeKernel(failing=())
    k.cache["x"] = _FakeFuture(lambda _: None, lambda _: None, None)   # never resolved
    k.cache["y"] = "Ky"
    pc._drop_unfinished([pc.WarmItem("x", k, (1,), ("x",), {})])
    assert set(k.cache) == {"y"}


def test_serial_compile_names_failures(monkeypatch):
    k = _FakeKernel(failing={"b"})
    items = [pc.WarmItem(n, k, (1,), (n,), {}) for n in ("a", "b")]
    n_fail, fails = pc._compile(items, CPU, None)
    assert n_fail == 1 and fails[0].startswith("b:") and set(k.cache) == {"a"}


# ---------------------------------------------------------------------------
# (d) the compile watcher
# ---------------------------------------------------------------------------

def _build(watch, cache_hit=False, name="_cutfill"):
    """One kernel build as Triton's compilation listener reports it."""
    src = SimpleNamespace(fn=SimpleNamespace(__qualname__=name), signature={"S": "*fp32"})
    assert watch.listener(src=src, metadata={}, metadata_group={}, times=None,
                          cache_hit=cache_hit) is None


def test_watch_counts_builds_by_phase_and_tells_compiles_from_loads(monkeypatch):
    monkeypatch.delenv(pc.STRICT_ENV, raising=False)
    w = pc.CompileWatch()
    _build(w)                                   # outside both phases: not counted
    w.setup = True
    _build(w)
    _build(w, cache_hit=True)
    w.setup, w.scanning = False, True
    _build(w)                                   # compiled during the scan
    _build(w, cache_hit=True)                   # loaded from the disk cache
    assert (w.setup_compiles, w.setup_loads, w.scan_compiles, w.scan_loads) == (1, 1, 1, 1)
    assert [e.split(":")[0] for e in w.events] == ["compiled", "loaded"]
    w.check()                                   # not strict: no error


def test_strict_mode_refuses_compiles_not_loads(monkeypatch):
    monkeypatch.setenv(pc.STRICT_ENV, "1")
    pc.reset()
    w = pc.watch()
    w._installed = True
    pc.start_scan()
    _build(w, cache_hit=True)
    pc.check()                                  # a load is logged, not refused
    _build(w)
    with pytest.raises(pc.CompileInScanError):
        pc.check()
    pc.check()                                  # each compile is reported once
    w._installed = False
    pc.reset()


def test_finish_restores_the_previous_listener_and_stops_counting():
    from triton import knobs

    seen = []

    def prev(**kw):
        seen.append(kw["cache_hit"])

    old = knobs.compilation.listener
    knobs.compilation.listener = prev
    try:
        pc.reset()
        w = pc.watch()
        assert w.install()
        assert knobs.compilation.listener == w.listener
        pc.start_scan()
        assert w.scanning
        _build(w, cache_hit=True)
        assert seen == [True]                    # chained
        pc.finish()
        assert not w.scanning
        assert knobs.compilation.listener is prev
        assert pc.stats()["scan_loads"] == 1
    finally:
        knobs.compilation.listener = old
        pc.reset()


def test_the_watcher_is_disarmed_on_every_path_out_of_the_scan():
    """`run_compute` calls `finish()` if the scan fails to start and from the
    scan's own `finally`, and checks strict mode after it."""
    import inspect

    from nova_bf import compute

    src = inspect.getsource(compute.run_compute)
    i = src.index("_precompile.start_scan()")
    head, tail = src[:i], src[i:]
    assert head.rindex("    try:") > head.rindex("_precompile.prepare(")
    assert tail.index("except BaseException:") < tail.index("_precompile.finish()")
    rest = tail[tail.index("_precompile.finish()") + 1:]
    assert rest.index("finally:") < rest.index("_precompile.finish()") < rest.index(
        "_precompile.check()\n\n    # Wait for GPU work")


def test_bad_knobs_warn_and_use_defaults(monkeypatch):
    monkeypatch.setenv(pc.WORKERS_ENV, "lots")
    assert pc.workers() == pc.WORKERS_DEFAULT
    monkeypatch.setenv(pc.WORKERS_ENV, "0")
    assert pc.workers() == pc.WORKERS_DEFAULT
    monkeypatch.setenv(pc.WORKERS_ENV, "3")
    assert pc.workers() == 3
    monkeypatch.setenv(pc.MODE_ENV, "auto")
    assert pc.mode() == "full"
    monkeypatch.delenv(pc.MODE_ENV)
    assert pc.mode() == "full"


def test_prepare_never_raises_from_planning_and_says_why(monkeypatch):
    monkeypatch.delenv(pc.MODE_ENV, raising=False)
    pc.reset()

    def boom(cfg, device):
        raise RuntimeError("no queries")

    monkeypatch.setattr(pc, "plan_from_config", boom)
    got = pc.prepare(SimpleNamespace(), CPU)
    assert got["planned"] == 0 and "seconds" in got and "no queries" in got["plan_error"]
    pc.reset()


def test_off_mode_plans_nothing_but_still_watches(monkeypatch):
    monkeypatch.setenv(pc.MODE_ENV, "off")
    pc.reset()
    got = pc.prepare(SimpleNamespace(), CPU, _dense_plan({64}, 6))
    assert got["mode"] == "off" and "seconds" in got
    pc.start_scan()
    assert pc.watch().scanning
    pc.reset()


def test_cli_precompile_refuses_without_cuda(monkeypatch, tmp_path):
    from click.testing import CliRunner

    from nova_bf import cli

    monkeypatch.setenv("NOVA_BF_DEVICE", "cpu")
    r = CliRunner().invoke(cli.main, ["precompile", str(tmp_path / "missing.yaml")])
    assert r.exit_code != 0 and "CUDA" in r.output


def test_cli_precompile_fails_when_planning_fails(monkeypatch):
    from click.testing import CliRunner

    from nova_bf import cli, compute

    monkeypatch.setattr(compute, "_select_device", lambda torch: "cuda")
    monkeypatch.setattr(cli, "load_config", lambda path: SimpleNamespace())
    monkeypatch.setattr(pc, "prepare", lambda cfg, dev: {"planned": 0, "plan_error": "boom"})
    r = CliRunner().invoke(cli.main, ["precompile", "x.yaml"])
    assert r.exit_code != 0 and "boom" in r.output
    monkeypatch.setattr(pc, "prepare", lambda cfg, dev: {"planned": 3, "failed": 0,
                                                         "seconds": 1.0})
    monkeypatch.setattr(pc, "stats", lambda: {"setup_compiles": 2, "setup_loads": 1})
    r = CliRunner().invoke(cli.main, ["precompile", "x.yaml"])
    assert r.exit_code == 0 and "2 compiled" in r.output and "1 already" in r.output


# ---------------------------------------------------------------------------
# (e) searches with a `rows` subset, wider slices, no listener
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("vt,metric", [("dense", "cosine"), ("dense", "dot"),
                                       ("sparse", "dot")])
def test_one_pass_top_k_of_a_rows_subset_is_planned(record, vt, metric):
    """A search with a `rows` block reads `scores[qsel]` (a row block of the
    shared score matrix) and, for dense cosine, its query norms as a view at
    the block's first row; both can start unaligned. The scan passes them as
    they are, so the plan covers those versions."""
    from nova_bf.compute import _precompile_plan

    rec = record(tk, "_cutfill")
    NQ, LO, k = 42, 21, 8
    specs = [_spec(metric, vt), _spec(metric, vt)]
    Q = torch.zeros(NQ, 16)
    qn = torch.ones(NQ) if metric == "cosine" else None
    qsel = [None, slice(LO, NQ)]
    cos = [None, None]
    if vt == "dense" and metric == "cosine":
        cos = [qn, qn[qsel[1]].contiguous()]
        assert cos[1].data_ptr() % 16 != 0          # the scan keeps the view
    plan = _precompile_plan(specs, [Q, Q], [None, list(range(LO, NQ))], NQ, {vt: 64},
                            cfg=_cfg(), device=CPU, mv_docs_per_slice=None,
                            spec_q_norms=[qn, qn], spec_qsel=qsel, spec_cos_scale=cos,
                            spec_thr=None)
    planned = planned_keys(plan, "topk")
    for n in (33, 40, 64):
        block = torch.randn(NQ, n)[qsel[1]]
        for cs in ((torch.rand(n) + 1,) if cos[1] is not None else (None,)):
            tk.topk(block, torch.arange(n, dtype=torch.int64), k, cos[1],
                    torch.zeros(NQ - LO, dtype=torch.int64),
                    torch.arange(n, dtype=torch.int64), cscale=cs)
    assert any(c.args[0].data_ptr() % 16 for c in rec.calls)   # some start unaligned
    assert recorded_keys(rec) <= planned


def test_multivector_rows_subset_is_planned(record):
    from nova_bf.compute import _precompile_plan

    rec = record(tk, "_cutfill")
    NQ, LO, k, per = 30, 5, 8, 24
    mvq = SimpleNamespace(flat=torch.zeros(0, 16))
    spec = _spec("dot", "multivector")
    plan = _precompile_plan([spec], [mvq], [list(range(LO, NQ))], NQ, {"multivector": per},
                            cfg=_cfg(), device=CPU, mv_docs_per_slice=per,
                            spec_q_norms=[None], spec_qsel=[slice(LO, NQ)],
                            spec_cos_scale=[None], spec_thr=None)
    for n in (9, 21, 24):
        block = torch.randn(NQ, n)[LO:]
        tk.topk(block, torch.arange(n, dtype=torch.int64), k, None,
                torch.zeros(NQ - LO, dtype=torch.int64), torch.arange(n, dtype=torch.int64))
    assert recorded_keys(rec) <= planned_keys(plan, "topk")


def test_qsel_start():
    from nova_bf.compute import _qsel_start
    assert _qsel_start(None) == 0 and _qsel_start(slice(0, 5)) == 0
    assert _qsel_start(slice(7, 9)) == 7
    assert _qsel_start(torch.tensor([3, 4])) == 0      # an index selection is copied


def test_widths_follow_a_batch_larger_than_the_top_k_limit():
    """Tile-rescore NT_P2 and the block-skip bound's NSP keep growing past
    8192 rows; a larger configured slice size is planned to its end."""
    plan = _sparse_plan(4, set(), 50, block_skip=True, sub=64)
    plan.widths["sparse"], plan.batch["sparse"] = None, 16384
    nsps = {it.kwargs["NSP"] for it in pc.plan_items(plan) if it.label == "block-bound"}
    assert max(nsps) == 256
    d = _dense_plan(None, 9000, d=32, twopass=True, tiles=True, batch=16384)
    nt = {it.kwargs["NT_P2"] for it in pc.plan_items(d) if it.label == "tile-rescore"}
    assert max(nt) == 128


def test_without_a_listener_kernels_still_compile_and_strict_mode_warns(monkeypatch, caplog):
    import triton

    monkeypatch.setattr(triton.knobs, "compilation", SimpleNamespace())  # no listener
    monkeypatch.setenv(pc.STRICT_ENV, "1")
    monkeypatch.delenv(pc.MODE_ENV, raising=False)
    pc.reset()
    called = []
    monkeypatch.setattr(pc, "_compile", lambda items, dev, am: called.append(len(items)) or (0, []))
    got = pc.prepare(SimpleNamespace(), CPU, _dense_plan({64}, 6))
    assert called and called[0] > 0 and got["planned"] > 0
    assert pc.stats()["watch"] == "no-listener"
    pc.start_scan()
    assert not pc.watch().scanning
    with caplog.at_level("WARNING", logger="nova_bf.precompile"):
        pc.check()                                   # cannot enforce: warns, no raise
    assert any("cannot be counted or refused" in r.getMessage() for r in caplog.records)
    pc.reset()


def test_an_interrupt_during_the_setup_phase_restores_the_listener(monkeypatch):
    from triton import knobs

    old = knobs.compilation.listener
    pc.reset()
    monkeypatch.delenv(pc.MODE_ENV, raising=False)

    def interrupted(items, dev, am):
        raise KeyboardInterrupt

    monkeypatch.setattr(pc, "_compile", interrupted)
    with pytest.raises(KeyboardInterrupt):
        pc.prepare(SimpleNamespace(), CPU, _dense_plan({64}, 6))
    assert knobs.compilation.listener is old
    pc.reset()


def test_a_callers_planning_failure_is_recorded(monkeypatch):
    monkeypatch.delenv(pc.MODE_ENV, raising=False)
    pc.reset()
    monkeypatch.setattr(pc, "_compile", lambda items, dev, am: (0, []))
    got = pc.prepare(SimpleNamespace(), CPU, pc.RunPlan([], device=CPU),
                     plan_error="ValueError: bad")
    assert got["plan_error"] == "ValueError: bad" and got["planned"] == 0
    pc.reset()

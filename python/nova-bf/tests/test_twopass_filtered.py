"""Two-pass scoring and per-query filters (`twopass.per_query_allowed`).

A dense score group whose members ALL carry a per-query filter scores in one
pass by default; `NOVA_BF_TWOPASS_PER_QUERY=1` allows the two-pass for it
again. Groups with any unfiltered or fixed-filter member keep the two-pass
either way.

WHAT THIS FILE PINS
-------------------
1. The plan (`_twopass_group_plan`): a per-query-only group gets no two-pass
   group by default and gets one with the knob; unfiltered, fixed-filter and
   mixed groups keep it with the knob off.
2. The knob parses strictly and the run manifest records it.
3. End to end: a per-query filtered run gives the same results with the knob
   on (two-pass engaged) and off (two-pass never engaged).
4. The file skip: a compacted call agrees with the full group's plan (no
   two-pass on either side), so compaction is not refused to keep a
   two-pass, and the compacted run matches the uncompacted one.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from nova_bf import compute as C
from nova_bf import file_skip as FS
from nova_bf import twopass
from nova_bf.config import Filter, FilterCondition, RangeFromQuery, SearchSpec

import test_file_skip as T

ENV = "NOVA_BF_TWOPASS_PER_QUERY"

PER_QUERY = Filter(must=[FilterCondition(field="num",
                                         range_from_query=RangeFromQuery(gte="lo"))])
FIXED = Filter(must=[FilterCondition(field="cat", match="a")])


@pytest.fixture
def cpu_twopass(monkeypatch):
    monkeypatch.setenv("NOVA_BF_TWOPASS_ON_CPU", "1")
    monkeypatch.delenv("NOVA_BF_NO_TWOPASS", raising=False)
    monkeypatch.delenv(ENV, raising=False)
    twopass.reset()
    yield
    twopass.reset()


def _plan(filters, metric="dot"):
    """`_twopass_group_plan` for one score group whose members read one Q and
    carry `filters`."""
    n = len(filters)
    Q = torch.randn(32, 16)
    qn = Q.norm(dim=1) if metric == "cosine" else None
    specs = [SimpleNamespace(filter=f) for f in filters]
    return C._twopass_group_plan({(metric, False): list(range(n))}, specs, [Q] * n,
                                 [qn] * n, [None] * n, "cpu", True)


@pytest.mark.parametrize("metric", ["dot", "cosine"])
def test_a_per_query_only_group_scores_one_pass_unless_allowed(cpu_twopass, monkeypatch,
                                                                metric):
    assert _plan([PER_QUERY], metric) == {}
    assert _plan([PER_QUERY, PER_QUERY], metric) == {}
    monkeypatch.setenv(ENV, "1")
    assert _plan([PER_QUERY], metric)
    assert _plan([PER_QUERY, PER_QUERY], metric)


@pytest.mark.parametrize("filters", [[None], [FIXED], [None, PER_QUERY],
                                     [PER_QUERY, FIXED], [None, FIXED, PER_QUERY]],
                         ids=["unfiltered", "fixed", "mixed_unfiltered", "mixed_fixed",
                              "mixed_all"])
def test_groups_with_a_non_per_query_member_keep_the_two_pass(cpu_twopass, filters):
    assert _plan(filters)


def test_the_knob_parses_strictly(monkeypatch):
    for raw, want in (("1", True), ("true", True), ("ON", True), ("yes", True),
                      ("0", False), ("false", False), ("off", False), ("no", False),
                      ("", False)):
        monkeypatch.setenv(ENV, raw)
        assert twopass.per_query_allowed() is want, raw
    monkeypatch.delenv(ENV)
    assert twopass.per_query_allowed() is False
    monkeypatch.setenv(ENV, "maybe")
    with pytest.raises(ValueError, match=ENV):
        twopass.per_query_allowed()


def test_the_rule_is_logged_once_per_run(cpu_twopass, caplog):
    import logging

    def run():
        with caplog.at_level(logging.INFO, logger=twopass.logger.name):
            caplog.clear()
            for _ in range(3):
                _plan([PER_QUERY])
        return [r for r in caplog.records if ENV in r.getMessage()]

    assert len(run()) == 1
    assert len(run()) == 0
    twopass.reset()
    assert len(run()) == 1


def _e2e(tmp_path, monkeypatch, data, tag, searches, *, allow, skip):
    """One CPU run with the two-pass forced to engage wherever it is planned;
    `allow` sets the knob and `skip` the file skip."""
    monkeypatch.setenv(ENV, "1" if allow else "0")
    twopass.reset()
    cdir, qpath, _ = data
    out, st = T._run(monkeypatch, T._cfg(cdir, qpath, tmp_path / tag, searches,
                                         dense_batch_size=32), skip)
    return out, st, twopass.stats()


@pytest.fixture
def e2e_data(tmp_path, monkeypatch):
    T._tp_cpu(monkeypatch)
    dim = 64
    cdir = T._corpus(tmp_path, rows=64, dim=dim)
    qpath = T._queries(tmp_path, n_q=48, dim=dim)
    return cdir, qpath, dim


@pytest.mark.parametrize("metric", ["dot", "cosine"])
def test_per_query_results_match_with_and_without_the_two_pass(tmp_path, monkeypatch,
                                                               e2e_data, metric):
    cdir, qpath, dim = e2e_data
    searches = [SearchSpec(name="s", vector_type="dense", metric=metric, k=5,
                           filter=T.FILTERS["must"])]
    on, _, st_on = _e2e(tmp_path, monkeypatch, e2e_data, "on", searches,
                        allow=True, skip=False)
    off, _, st_off = _e2e(tmp_path, monkeypatch, e2e_data, "off", searches,
                          allow=False, skip=False)
    assert st_on["slices_twopass"] > 0, st_on
    assert st_off["slices_twopass"] == 0, st_off
    assert st_on["per_query"] is True and st_off["per_query"] is False
    T._compare(cdir, qpath, off, on, f"per_query/{metric}", metric, dim=dim)


def test_the_manifest_records_the_rule(tmp_path, monkeypatch, e2e_data):
    searches = [SearchSpec(name="s", vector_type="dense", metric="dot", k=5,
                           filter=T.FILTERS["range"])]
    _e2e(tmp_path, monkeypatch, e2e_data, "m", searches, allow=False, skip=False)
    (p,) = (tmp_path / "m").glob("_bf_manifest_*_compute.json")
    assert json.loads(p.read_text())["params"]["kernels"]["twopass"]["per_query"] is False


def test_a_mixed_group_keeps_the_two_pass_end_to_end(tmp_path, monkeypatch, e2e_data):
    """An unfiltered member on the same score group keeps the group on the
    two-pass with the knob off."""
    searches = [SearchSpec(name="s", vector_type="dense", metric="dot", k=5,
                           filter=T.FILTERS["must"]),
                SearchSpec(name="all", vector_type="dense", metric="dot", k=5)]
    _, _, st = _e2e(tmp_path, monkeypatch, e2e_data, "mixed", searches,
                    allow=False, skip=False)
    assert st["slices_twopass"] > 0, st


def test_a_compacted_call_agrees_with_the_full_groups_plan(monkeypatch):
    """Two whole-matrix per-query members with interleaved live rows: with the
    knob on the compaction is refused to keep the group's two-pass
    (`two_pass_kept`); with it off neither the full group nor the compacted
    call has two-pass groups, so the group compacts."""
    T._tp_cpu(monkeypatch)
    f1, f2 = T._num_filter("a"), T._num_filter("b")
    specs = [SearchSpec(name="x", vector_type="dense", metric="dot", k=4, filter=f1),
             SearchSpec(name="y", vector_type="dense", metric="dot", k=4, filter=f2)]
    n_q = 64
    live1 = np.zeros(n_q, bool)
    live1[0:20:2] = True
    live2 = np.zeros(n_q, bool)
    live2[1:20:2] = True
    args = T._compact_args(specs, n_q, [None, None], {f1: live1, f2: live2})

    FS.reset(True, 1.0)
    assert C._compact_group(*args) is None
    assert FS.usage()["groups_two_pass_kept"] == 1

    monkeypatch.setenv(ENV, "0")
    FS.reset(True, 1.0)
    cp = C._compact_group(*args)
    assert isinstance(cp, C._Compaction)
    assert cp.config.tp_keys == frozenset()
    groups = C._score_groups(cp.members, specs, [None, None])
    assert C._twopass_group_plan(groups, specs, cp.spec_Q, cp.spec_q_norms, cp.qsel,
                                 "cpu", True) == {}
    assert FS.usage()["groups_two_pass_kept"] == 0


def test_file_skip_compacts_a_per_query_group_and_matches(tmp_path, monkeypatch, e2e_data):
    """With the knob off the compacted run never engages the two-pass and
    gives the uncompacted run's results."""
    cdir, qpath, dim = e2e_data
    searches = [SearchSpec(name="s1", vector_type="dense", metric="dot", k=5,
                           filter=T.FILTERS["must"]),
                SearchSpec(name="s2", vector_type="dense", metric="dot", k=5,
                           filter=T.FILTERS["range"])]
    on, st, tp_on = _e2e(tmp_path, monkeypatch, e2e_data, "skip_on", searches,
                         allow=False, skip=True)
    off, _, tp_off = _e2e(tmp_path, monkeypatch, e2e_data, "skip_off", searches,
                          allow=False, skip=False)
    assert st["groups_compacted"] > 0 and st["groups_two_pass_kept"] == 0, st
    assert tp_on["slices_twopass"] == 0 and tp_off["slices_twopass"] == 0
    T._compare(cdir, qpath, on, off, "skip", "dot", dim=dim)

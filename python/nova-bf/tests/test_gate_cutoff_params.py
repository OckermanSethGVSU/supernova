"""The pruning-gate cut-offs settable from `params:` (two-pass engage
thresholds, sparse block-skip adaptive gate): defaults, validation, the
environment-over-YAML precedence, and that the values reach the modules that
use them and their manifest sections."""

from __future__ import annotations

import logging

import pytest
import yaml
from pydantic import ValidationError

from nova_bf import sparse_block_skip as bs
from nova_bf import twopass
from nova_bf.config import ParamsConfig

ENV_VARS = ("NOVA_BF_TWOPASS_THRESHOLD", "NOVA_BF_TWOPASS_TILE_THRESHOLD",
            "NOVA_BF_SPARSE_BLOCK_SKIP", "NOVA_BF_SPARSE_BLOCK_SKIP_MIN_DEAD",
            "NOVA_BF_SPARSE_BLOCK_SKIP_REPROBE", "NOVA_BF_TWOPASS_RESCORE")


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for v in ENV_VARS:
        monkeypatch.delenv(v, raising=False)
    twopass.reset()
    bs.reset()
    yield
    twopass.reset()
    bs.reset()


# --- config ---------------------------------------------------------------------


def test_defaults_match_the_module_defaults():
    p = ParamsConfig()
    assert p.two_pass_threshold == twopass.DEFAULT_THRESHOLD == 0.5
    assert p.two_pass_tile_threshold == twopass.DEFAULT_TILE_THRESHOLD == 0.2
    assert p.sparse_block_skip_min_dead == bs._ENV_DEFAULTS["min_dead"] == 0.15
    assert p.sparse_block_skip_reprobe == bs._ENV_DEFAULTS["reprobe"] == 16


def test_yaml_values_parse():
    p = ParamsConfig(**yaml.safe_load("""
two_pass_threshold: 0.7
two_pass_tile_threshold: 0
sparse_block_skip_min_dead: 1
sparse_block_skip_reprobe: 3
"""))
    assert (p.two_pass_threshold, p.two_pass_tile_threshold) == (0.7, 0.0)
    assert (p.sparse_block_skip_min_dead, p.sparse_block_skip_reprobe) == (1.0, 3)


@pytest.mark.parametrize("field", ["two_pass_threshold", "two_pass_tile_threshold",
                                   "sparse_block_skip_min_dead"])
@pytest.mark.parametrize("bad", [-0.01, 1.01, float("nan"), float("inf"), True,
                                 "abc"])
def test_fractions_outside_0_1_are_rejected(field, bad):
    with pytest.raises(ValidationError, match=field):
        ParamsConfig(**{field: bad})


@pytest.mark.parametrize("bad", [0, -1, 1.5, True, "4"])
def test_reprobe_must_be_a_positive_int(bad):
    with pytest.raises(ValidationError, match="sparse_block_skip_reprobe"):
        ParamsConfig(sparse_block_skip_reprobe=bad)


# --- two-pass -------------------------------------------------------------------


def test_twopass_uses_the_configured_cutoffs():
    assert twopass.threshold("slice") == 0.5
    assert twopass.threshold("tiles") == 0.2
    twopass.set_thresholds(0.7, 0.05)
    assert twopass.threshold("slice") == 0.7
    assert twopass.threshold("tiles") == 0.05
    twopass.set_thresholds(None, 0.3)                 # None = default
    assert twopass.threshold("slice") == 0.5
    assert twopass.threshold("tiles") == 0.3
    twopass.reset()                                    # per run
    assert twopass.threshold("tiles") == 0.2


def test_twopass_env_overrides_yaml(monkeypatch):
    twopass.set_thresholds(0.7, 0.05)
    monkeypatch.setenv("NOVA_BF_TWOPASS_THRESHOLD", "0.9")
    monkeypatch.setenv("NOVA_BF_TWOPASS_TILE_THRESHOLD", "0.0")
    assert twopass.threshold("slice") == 0.9
    assert twopass.threshold("tiles") == 0.0


def test_twopass_bad_env_falls_back_to_the_configured_value(monkeypatch, caplog):
    twopass.set_thresholds(0.7, 0.05)
    monkeypatch.setenv("NOVA_BF_TWOPASS_THRESHOLD", "1.5")
    monkeypatch.setenv("NOVA_BF_TWOPASS_TILE_THRESHOLD", "abc")
    with caplog.at_level(logging.WARNING, logger="nova_bf.twopass"):
        assert twopass.threshold("slice") == 0.7
        assert twopass.threshold("tiles") == 0.05
    assert any("NOVA_BF_TWOPASS_THRESHOLD" in r.getMessage() for r in caplog.records)


@pytest.mark.parametrize("bad", [-0.1, 1.5, float("nan")])
def test_twopass_set_thresholds_rejects_non_fractions(bad):
    with pytest.raises(ValueError, match="live fraction"):
        twopass.set_thresholds(bad, None)
    with pytest.raises(ValueError, match="live fraction"):
        twopass.set_thresholds(None, bad)


def test_twopass_stats_record_the_effective_cutoffs(monkeypatch):
    twopass.set_rescore_mode("tiles")
    twopass.set_thresholds(0.7, 0.05)
    monkeypatch.setenv("NOVA_BF_TWOPASS_THRESHOLD", "0.9")
    st = twopass.stats()
    assert st["engage_threshold"] == 0.05
    assert st["engage_thresholds"] == {"slice": 0.9, "tiles": 0.05}


# --- sparse block skip ------------------------------------------------------------


def test_sparse_gate_uses_the_configured_values():
    bs.configure("on", 16, True, min_dead=0.4, reprobe=3)
    assert bs._min_dead() == 0.4 and bs._reprobe() == 3
    a = bs.usage()["adaptive"]
    assert a["min_dead"] == 0.4 and a["reprobe"] == 3
    bs.configure("on", 16, True)                       # None = default
    assert bs._min_dead() == 0.15 and bs._reprobe() == 16


def test_sparse_env_overrides_yaml(monkeypatch):
    monkeypatch.setenv("NOVA_BF_SPARSE_BLOCK_SKIP_MIN_DEAD", "0.9")
    bs.configure("on", 16, True, min_dead=0.4, reprobe=3)
    assert bs._min_dead() == 0.9 and bs._reprobe() == 3
    monkeypatch.setenv("NOVA_BF_SPARSE_BLOCK_SKIP_REPROBE", "5")
    bs.configure("on", 16, True, min_dead=0.4, reprobe=3)
    assert bs._reprobe() == 5
    monkeypatch.setenv("NOVA_BF_SPARSE_BLOCK_SKIP_REPROBE", "0")
    with pytest.raises(ValueError, match="NOVA_BF_SPARSE_BLOCK_SKIP_REPROBE"):
        bs.configure("on", 16, True, reprobe=3)


@pytest.mark.parametrize("kw", [{"min_dead": -0.1}, {"min_dead": 1.5},
                                {"min_dead": float("nan")}, {"reprobe": 0},
                                {"reprobe": 2.5}, {"reprobe": True}])
def test_sparse_configure_rejects_bad_values(kw):
    with pytest.raises(ValueError, match="params.sparse_block_skip_"):
        bs.configure("on", 16, True, **kw)


# --- run setup ---------------------------------------------------------------------


def test_run_setup_passes_the_params_on(monkeypatch, tmp_path):
    """`run_compute` hands the four values to the modules before any data is
    read (the corpus and queries here do not exist)."""
    from nova_bf import compute
    from nova_bf.config import (BruteForceConfig, CorpusConfig, OutputConfig,
                                QueriesConfig, SearchSpec)

    seen = {}

    class _Stop(Exception):
        pass

    def fake_configure(mode="off", sub=64, elide=True, min_dead=None, reprobe=None):
        seen["thresholds"] = (twopass.threshold("slice"), twopass.threshold("tiles"))
        seen["sparse"] = (min_dead, reprobe)
        raise _Stop

    monkeypatch.setattr(bs, "configure", fake_configure)
    cfg = BruteForceConfig(
        corpus=CorpusConfig(path=str(tmp_path / "nope")),
        queries=QueriesConfig(path=str(tmp_path / "nope.parquet")),
        output=OutputConfig(path=str(tmp_path / "out")),
        params=ParamsConfig(two_pass_threshold=0.6, two_pass_tile_threshold=0.1,
                            sparse_block_skip_min_dead=0.3,
                            sparse_block_skip_reprobe=7),
        searches=[SearchSpec(name="d", metric="dot", k=1)],
    )
    with pytest.raises(_Stop):
        compute.run_compute(cfg, num_jobs=1, job_rank=0)
    assert seen == {"thresholds": (0.6, 0.1), "sparse": (0.3, 7)}

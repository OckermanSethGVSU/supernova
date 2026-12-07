"""io_tune: file selection (nova-bf's include/exclude), the recommendation rule,
and one end-to-end sweep on a tiny local sharded corpus (native reads of local
paths, no GPU, no S3)."""
import csv
import glob
import json
import os
import subprocess
import sys
import threading
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from bench.data import io_tune, sources
from bench.data.sources import FileRef

pytest.importorskip("rust_fetch")


def _corpus(root, shards=2, per=2, rows=300, d=16, dtype=np.float32):
    rng = np.random.default_rng(0)
    for s in range(shards):
        os.makedirs(root / f"data/{s:03d}", exist_ok=True)
        for f in range(per):
            x = rng.standard_normal((rows, d), dtype=np.float32).astype(dtype)
            pq.write_table(pa.table({"id": [f"{s}-{f}-{i}" for i in range(rows)],
                                     "emb": pa.array(list(x), pa.list_(pa.from_numpy_dtype(dtype)))}),
                           str(root / f"data/{s:03d}/f{f}.parquet"), row_group_size=rows)
    return root / "data"


def test_filter_files_is_nova_bfs_rule():
    files = [FileRef(p, 1) for p in ("b/000/x.parquet", "b/001/y.parquet", "b/prep/z.parquet")]
    keep = lambda inc, exc: [f.path for f in io_tune.filter_files(files, inc, exc)]
    assert keep(r"/\d{3}/", None) == ["b/000/x.parquet", "b/001/y.parquet"]
    assert keep(None, "/prep/") == ["b/000/x.parquet", "b/001/y.parquet"]
    assert keep(r"/\d{3}/", "/001/") == ["b/000/x.parquet"]  # include first, then exclude
    assert keep(None, None) == [f.path for f in files]


def _t(p, c, gbps, readers=None, m=16, mem=None, lo=None, hi=None):
    return {"prefetch": p, "conc": c, "part_mib": m, "readers": readers or p, "GBps": gbps,
            "GBps_min": gbps if lo is None else lo, "GBps_max": gbps if hi is None else hi,
            "mem_peak_GB": mem, "wall_s": 1.0}


TABLE = [_t(4, 512, 1.0), _t(8, 512, 2.9), _t(16, 512, 3.0), _t(8, 1024, 2.95)]


def test_recommend_picks_the_cheapest_setting_that_is_good_enough():
    # no ceiling: within 3% of the best median (3.0 -> 2.91): 8/512 is too slow by a hair,
    # 8/1024 and 16/512 qualify; fewer files in flight wins
    rec, bar, basis = io_tune.recommend(TABLE, None, 0.03)
    assert (rec["prefetch"], rec["conc"]) == (8, 1024) and bar == pytest.approx(2.91)
    assert basis == "best"
    # with a need the cheapest setting meeting it wins
    rec, _, basis = io_tune.recommend(TABLE, 0.9, 0.03)
    assert (rec["prefetch"], rec["conc"]) == (4, 512) and basis == "gpu"
    # nothing meets it: the fastest, so the verdict can say NOT SUSTAINED
    rec, _, _ = io_tune.recommend(TABLE, 5.0, 0.03)
    assert rec["GBps"] == 3.0


def test_recommend_bar_is_within_of_the_lower_of_ceiling_and_best():
    # ceiling at the best: bar = 0.95 x 3.0 = 2.85; 8/512 (2.9) is the smallest setting at or
    # above it, although 16/512 is faster
    rec, bar, basis = io_tune.recommend(TABLE, None, 0.05, ceiling=3.0)
    assert (rec["prefetch"], rec["conc"]) == (8, 512) and bar == pytest.approx(2.85)
    assert basis == "best"
    # a ceiling above the best does not raise the bar (the best is at or under the network)
    rec, bar, basis = io_tune.recommend(TABLE, None, 0.03, ceiling=10.0)
    assert basis == "best" and bar == pytest.approx(2.91) and (rec["prefetch"], rec["conc"]) == (8, 1024)
    # a ceiling below the best caps the bar: 0.99 x 2.93 = 2.9007, which 8/1024 reaches;
    # 0.99 x the best (3.0) would be 2.97, which only 16/512 reaches
    rec, bar, basis = io_tune.recommend(TABLE, None, 0.01, ceiling=2.93)
    assert (rec["prefetch"], rec["conc"]) == (8, 1024) and basis == "ceiling"
    assert bar == pytest.approx(0.99 * 2.93)
    # a median exactly at the bar counts (no ceiling, 25 %: bar 0.75 x 4.0 = 3.0)
    t = TABLE + [_t(32, 512, 4.0)]
    rec, bar, _ = io_tune.recommend(t, None, 0.25)
    assert bar == 3.0 and (rec["prefetch"], rec["conc"]) == (16, 512)


def test_recommend_cost_order():
    # fewer files in flight first, then fewer GETs, readers, smaller parts
    tie = [_t(16, 512, 3.0), _t(8, 1024, 3.0), _t(8, 512, 3.0, m=32), _t(8, 512, 3.0, m=16),
           _t(8, 512, 3.0, readers=4, m=64)]
    rec, _, _ = io_tune.recommend(tie, None, 0.03, ceiling=3.0)
    assert (rec["prefetch"], rec["conc"], rec["readers"], rec["part_mib"]) == (8, 512, 4, 64)
    rec, _, _ = io_tune.recommend(tie[:4], None, 0.03, ceiling=3.0)
    assert (rec["prefetch"], rec["conc"], rec["part_mib"]) == (8, 512, 16)


def test_recommend_is_monotone_in_the_ceiling():
    """a higher ceiling never makes the pick cheaper, and no ceiling's pick costs more than
    the no-ceiling pick (the bar never exceeds (1 - within) x the best median)"""
    rng = np.random.default_rng(3)
    for _ in range(200):
        table = [_t(int(p), int(c), float(g)) for p, c, g in
                 zip(rng.choice([2, 4, 8, 16, 32], 8), rng.choice([256, 512, 1024], 8),
                     rng.uniform(0.5, 3.0, 8))]
        free, _, _ = io_tune.recommend(table, None, 0.03)
        prev = None
        for ceiling in np.linspace(0.1, 4.0, 40):
            rec, bar, _ = io_tune.recommend(table, None, 0.03, ceiling=float(ceiling))
            assert io_tune.cost(rec) <= io_tune.cost(free)
            assert bar <= 0.97 * max(t["GBps"] for t in table) + 1e-12
            if prev is not None:
                assert io_tune.cost(rec) >= io_tune.cost(prev)
            prev = rec


def test_recommend_skips_settings_over_the_memory_cap():
    table = [_t(4, 512, 3.0, mem=50.0), _t(8, 512, 3.0, mem=10.0)]
    rec, _, _ = io_tune.recommend(table, None, 0.03, ceiling=3.0, mem_cap=20.0)
    assert rec["prefetch"] == 8
    assert io_tune.recommend(table, None, 0.03, ceiling=3.0, mem_cap=5.0) == (None, None, None)


def test_close_calls_are_the_settings_within_their_spread_of_the_bar():
    table = [_t(4, 512, 2.80, lo=2.70, hi=2.95),   # 0.1 below the bar, spread 0.25: close
             _t(8, 512, 2.95, lo=2.94, hi=2.96),   # 0.05 above, spread 0.02: clear
             _t(16, 512, 2.92, lo=2.88, hi=2.93),  # 0.02 above, spread 0.05: close
             _t(32, 512, 2.50)]                    # one value, far below: clear
    got = {t["prefetch"] for t in io_tune.close_calls(table, 2.90)}
    assert got == {4, 16}
    lines = io_tune.format_table(table, 3.0, 4, bar=2.90)
    assert [l.endswith("close call") for l in lines[1:]] == [False, True, True, False]
    assert "min" in lines[0] and "max" in lines[0] and "% ceiling" in lines[0]


def test_ceiling_is_the_best_floor_median():
    rows = [{"files_in_flight": 4, "conc": 1, "part_mib": 1, "GBps": g, "wall_s": 1.0}
            for g in (1.0, 9.0, 2.0)] + \
           [{"files_in_flight": 8, "conc": 1, "part_mib": 1, "GBps": g, "wall_s": 1.0}
            for g in (3.0, 3.0, 3.0)] + \
           [{"files_in_flight": 16, "conc": 1, "part_mib": 1, "error": "x"}]
    ft = io_tune.summarise(rows, ["files_in_flight", "conc", "part_mib"])
    assert io_tune.ceiling_of(ft) == 3.0          # the 4-file median is 2.0 despite one 9.0
    assert {t["files_in_flight"]: (t["GBps_min"], t["GBps_max"]) for t in ft} == \
        {4: (1.0, 9.0), 8: (3.0, 3.0)}
    assert io_tune.ceiling_of([]) is None


def test_pick_files_lasts_the_pass_and_two_waves():
    files = [FileRef(f"f{i}", 10**9) for i in range(100)]
    got, why = io_tune.pick_files(files, 0, 20, 3.0, 8)
    assert len(got) == 60 and "20 s" in why                   # 60 GB at 3 GB/s
    assert len(io_tune.pick_files(files, 0, 20, 3.0, 64)[0]) == 64   # two waves of 32
    assert len(io_tune.pick_files(files, 7, 20, 3.0, 64)[0]) == 7    # explicit wins
    assert len(io_tune.pick_files(files, 0, 0, 3.0, 64)[0]) == 100   # no rule: all
    assert len(io_tune.pick_files(files[:5], 0, 20, 3.0, 8)[0]) == 5


class _FakeClient:
    def __init__(self):
        self.heads, self.reads = [], []

    def head(self, url):
        self.heads.append(url)
        return 0, f"etag-{url}"

    def read_ranges_into(self, url, buf, ranges, if_match=None):
        (off, n, dst), = ranges
        assert dst == 0 and n <= len(buf) and if_match == f"etag-{url}"
        self.reads.append((url, off, n, len(buf)))
        return n


def test_floor_reads_each_object_in_ranges_into_bounded_buffers():
    files = [FileRef(f"/o{i}", 10 * 2**20 + i) for i in range(5)]
    url = {r.path: r.path for r in files}
    c = _FakeClient()
    rows = io_tune.floor_one(files, url, c, 2, 4, 1, 3, None)
    assert [r["pass"] for r in rows] == [0, 1, 2] and all(r["files_in_flight"] == 2 for r in rows)
    # GB/s is every object's bytes over the pass's wall
    total = sum(r.size for r in files)
    assert all(r["bytes"] == total and r["GBps"] == pytest.approx(total / r["wall_s"] / 1e9)
               for r in rows)
    assert all(r["buffers"] == 2 * io_tune.BUFFERS_PER_THREAD for r in rows)
    # buffers: each thread's share of the GETs (4 / 2 = 2 parts of 1 MiB), not the object
    assert io_tune.floor_buffer_bytes(2, 4, 2**20, 10 * 2**20) == 2 * 2**20
    assert {b for *_, b in c.reads} == {2 * 2**20}
    # one HEAD per object read: the warm-up's 2 objects, then every object in every pass
    assert len(c.heads) == 2 + 3 * len(files)
    # every pass covers every object exactly, front to back
    for r in files:
        spans = sorted((o, n) for u, o, n, _ in c.reads if u == r.path)
        per_read = [x for x in spans]
        covered = {}
        for o, n in per_read:
            covered[o] = covered.get(o, 0) + 1
        offs = sorted(covered)
        reads = 1 + 3 if r.path in ("/o0", "/o1") else 3
        assert all(covered[o] == reads for o in offs)
        assert sum(n for o, n in spans) == reads * r.size
    # a small object fits one buffer: one read per object
    assert io_tune.floor_buffer_bytes(1, 1024, 16 << 20, 1000) == 1000


def test_a_short_floor_read_fails_the_setting():
    class Short(_FakeClient):
        def read_ranges_into(self, url, buf, ranges, if_match=None):
            return super().read_ranges_into(url, buf, ranges, if_match) - 1
    files = [FileRef("/o0", 3 * 2**20)]
    with pytest.raises(IOError, match="got"):
        io_tune.floor_one(files, {"/o0": "/o0"}, Short(), 1, 1, 1, 1, None)


def test_a_failed_floor_setting_is_an_error_row(monkeypatch):
    calls = []

    def one(files, url, client, nf, *a):
        calls.append(nf)
        if nf == 4:
            raise MemoryError("no room")
        return [{"files_in_flight": nf, "conc": 1, "part_mib": 1, "pass": 0, "GBps": 1.0,
                 "wall_s": 1.0}]
    monkeypatch.setattr(io_tune, "floor_one", one)
    monkeypatch.setattr(io_tune.sources, "native_client", lambda *a: object())
    monkeypatch.setattr(io_tune, "native_url", lambda fs, p: (p, None))
    rows = io_tune.floor([FileRef("/a", 1)], None, [8, 4, 2], 1, 1, 1, None, None)
    assert calls == [8, 4, 2]                                 # the tune went on
    assert [("error" in r, r["files_in_flight"]) for r in rows] == [(False, 8), (True, 4), (False, 2)]


FLOOR_RSS = """
import resource, sys
from bench.data import io_tune
from bench.data.sources import list_parquet, native_import
native_import()
fs, files = list_parquet(sys.argv[1])
r0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
io_tune.floor(files, fs, [len(files)], 4, 1, 1, None, None)
print((resource.getrusage(resource.RUSAGE_SELF).ru_maxrss - r0) * 1024)
"""


def test_floor_memory_does_not_grow_with_the_object_size(tmp_path):
    """the old floor held one whole object per file in flight; this one holds GETs x part
    size. Two incompressible 48 MiB objects, 4 GETs of 1 MiB: the peak grows by far less than
    one object."""
    d = tmp_path / "big"
    d.mkdir()
    rng = np.random.default_rng(1)
    for i in range(2):
        pq.write_table(pa.table({"b": [rng.bytes(1 << 20) for _ in range(48)]}),
                       str(d / f"f{i}.parquet"), compression="none")
    size = min(os.path.getsize(d / f) for f in os.listdir(d))
    p = subprocess.run([sys.executable, "-c", FLOOR_RSS, str(d) + "/"], capture_output=True,
                       text=True, timeout=300, cwd=os.path.dirname(os.path.dirname(
                           os.path.dirname(os.path.abspath(__file__)))))
    assert p.returncode == 0, p.stderr[-2000:]
    grew = int(p.stdout.split()[-1])
    assert grew < size / 4, (grew, size)


def test_gpu_rate_from_harness_csv_and_novabf_log(tmp_path):
    c = tmp_path / "h.csv"
    c.write_text("warmup,bytes,engine_call_s,merge_s\n1,1e9,9,0\n0,4e9,1.5,0.5\n0,4e9,3.5,0.5\n")
    assert io_tune.gpu_rate_from(str(c)) == pytest.approx((2.0 + 1.0) / 2)  # warmup row ignored
    log = tmp_path / "log"
    log.write_text("bf-bench io_workers=4 gb=1.0 wall_s=9 io_wait_s=1 gpu_s=9\n"
                   "bf-bench io_workers=4 gb=10.0 wall_s=5 io_wait_s=1 gpu_s=4.0\n")
    assert io_tune.gpu_rate_from(str(log)) == pytest.approx(2.5)  # the LAST (timed) line


def test_end_to_end_sweep_on_a_sharded_corpus(tmp_path):
    data = _corpus(tmp_path)
    out = tmp_path / "out"
    rc = io_tune.main([str(data), "--column", "emb", "--recursive", "--out", str(out),
                       "--prefetch", "1", "2", "--conc", "16", "--passes", "1",
                       "--warmup-files", "1", "--gpu-rate", "0.000001"])
    assert rc == 0
    s = json.load(open(out / "summary.json"))
    assert s["files"] == 4  # recursive listing found every shard
    assert {t["prefetch"] for t in s["sweep"]} == {1, 2}
    assert all(t["GBps"] > 0 for t in s["sweep"]) and s["floor"]
    rec = s["recommended"]
    assert rec["prefetch"] == 1  # a tiny GPU rate: the cheapest setting suffices
    assert all(t["mem_peak_GB"] > 0 for t in s["sweep"])  # measured, not estimated
    # a memory cap below every measured peak leaves nothing to recommend
    assert io_tune.recommend(s["sweep"], None, 0.03, mem_cap=1e-6) == (None, None, None)
    assert s["basis"] == "gpu" and s["ceiling_GBps"] > 0
    txt = open(out / "summary.txt").read()
    assert "verdict: SUSTAINED" in txt and "--prefetch 1 " in txt and "io_workers: 1" in txt
    rows = list(csv.DictReader(open(out / "sweep.csv")))
    assert len(rows) == 2  # one pass per setting
    assert all(r["rows"] == "1200" for r in rows)  # every pass read the whole corpus: 4 x 300
    assert s["ceiling_GBps"] == max(t["GBps"] for t in s["floor"])


def test_flat_listing_without_recursive_finds_nothing(tmp_path):
    data = _corpus(tmp_path)
    with pytest.raises(FileNotFoundError):
        io_tune.main([str(data), "--column", "emb", "--out", str(tmp_path / "o"), "--no-floor"])


@pytest.mark.slow
def test_nova_bf_config_drives_selection_columns_and_baseline(tmp_path):
    pytest.importorskip("nova_bf.config")
    data = _corpus(tmp_path)
    cfg = tmp_path / "nb.yaml"
    cfg.write_text(f"""
corpus: {{path: {data}, dense_column: emb, id_column: id, include: '/000/'}}
queries: {{path: {tmp_path}/q.parquet, dense_column: emb}}
output: {{path: {tmp_path}/o}}
params: {{io_workers: 3, rust_fetch_concurrency: 24, rust_fetch_part_mib: 8}}
searches: [{{vector_type: dense, metric: cosine, k: 5}}]
""")
    nb = io_tune.from_nova_bf_config(str(cfg))
    assert (nb["column"], nb["side_columns"], nb["io_workers"], nb["conc"], nb["part_mib"]) \
        == ("emb", ["id"], 3, 24, 8)
    out = tmp_path / "out"
    assert io_tune.main(["--config", str(cfg), "--out", str(out), "--prefetch", "1",
                         "--conc", "16", "--part-mib", "16", "--passes", "1",
                         "--warmup-files", "0", "--no-floor"]) == 0
    s = json.load(open(out / "summary.json"))
    assert s["files"] == 2  # include '/000/' kept one shard of two
    # the config's own setting was swept alongside the flags' grid
    got = {(t["prefetch"], t["conc"], t["part_mib"]) for t in s["sweep"]}
    assert (3, 24, 8) in got and (1, 16, 16) in got
    txt = open(out / "summary.txt").read()
    assert "side columns nova-bf also fetches: id" in txt and "your config (io_workers 3" in txt


def _rec_source(monkeypatch):
    """Record what every ParquetSource of the sweep is built with (the real one is built)."""
    seen = []
    real = io_tune.ParquetSource

    def make(*a, **kw):
        seen.append((a, kw))
        return real(*a, **kw)
    monkeypatch.setattr(io_tune, "ParquetSource", make)
    return seen


@pytest.mark.parametrize("scope,per_reader", [("total", 8), ("per-file", 16)])
def test_the_sweep_reads_as_a_gpu_leg(tmp_path, monkeypatch, scope, per_reader):
    """stored dtype (float16 here, never widened on the host), the GET scope and the overlap
    slots given, and a ring that counts them"""
    data = _corpus(tmp_path, dtype=np.float16)
    seen = _rec_source(monkeypatch)
    drains = []
    real_drain = io_tune.drain
    monkeypatch.setattr(io_tune, "drain",
                        lambda s, f, n=None, *rest: drains.append(n) or real_drain(s, f, n, *rest))
    out = tmp_path / "out"
    assert io_tune.main([str(data), "--column", "emb", "--recursive", "--out", str(out),
                         "--prefetch", "2", "--conc", "16", "--passes", "2", "--warmup-files", "1",
                         "--no-floor", "--range-scope", scope, "--extra-slots", "2"]) == 0
    (a, kw), = seen
    assert a[4] is None                                       # dtype: the stored one
    assert kw["range_scope"] == scope and kw["extra_slots"] == 2 and kw["read_mode"] == "native"
    assert kw["range_concurrency"] == 16 and kw["range_bytes"] == 16 << 20
    assert drains == [1, None, None]                          # warm-up first, then the passes
    s = json.load(open(out / "summary.json"))
    t, = s["sweep"]
    # 2 in flight + 1 held + 2 overlap slots of 300 x 16 float16 values
    assert t["ring_GB"] == pytest.approx((2 + 1 + 2) * 300 * 16 * 2 / 1e9)
    rows = list(csv.DictReader(open(out / "sweep.csv")))
    assert {int(r["per_reader_conc"]) for r in rows} == {per_reader}


def test_ceiling_and_rule_in_main(tmp_path, monkeypatch):
    """the ceiling is the best floor median, and caps the bar when it reads below the pipeline;
    with no floor at all the bar is the best median's"""
    data = _corpus(tmp_path)
    meds = {1: (1e-6, 3e-6, 2e-6), 2: (1e-6, 1e-6, 1e-6)}

    def one(files, url, client, nf, conc, part_mib, passes, *a):
        return [{"files_in_flight": nf, "conc": conc, "part_mib": part_mib, "pass": i,
                 "GBps": g, "wall_s": 1.0} for i, g in enumerate(meds[nf])]
    monkeypatch.setattr(io_tune, "floor_one", one)
    out = tmp_path / "out"
    args = [str(data), "--column", "emb", "--recursive", "--prefetch", "1", "2", "--conc", "16",
            "--passes", "1", "--warmup-files", "0", "--within", "0.05"]
    assert io_tune.main(args + ["--out", str(out)]) == 0
    s = json.load(open(out / "summary.json"))
    assert s["ceiling_GBps"] == 2e-6 and s["basis"] == "ceiling"
    assert s["target_GBps"] == pytest.approx(0.95 * 2e-6)
    assert s["recommended"]["prefetch"] == 1                  # the cheapest clears a tiny bar
    txt = open(out / "summary.txt").read()
    assert "within 5% of the network ceiling" in txt
    # a ceiling below the pipeline cannot be a true ceiling: shouted, and recorded
    assert any(w.startswith(io_tune.FLOOR_BELOW) for w in s["warnings"])
    assert "WARNING: " + io_tune.FLOOR_BELOW in txt

    def broken(*a):
        raise OSError("no network")
    monkeypatch.setattr(io_tune, "floor_one", broken)
    out2 = tmp_path / "out2"
    assert io_tune.main(args + ["--out", str(out2)]) == 0
    s = json.load(open(out2 / "summary.json"))
    best = max(t["GBps"] for t in s["sweep"])
    assert s["ceiling_GBps"] is None and s["basis"] == "best"
    assert s["target_GBps"] == pytest.approx(0.95 * best)
    txt = open(out2 / "summary.txt").read()
    assert "2 floor setting(s) failed" in txt and "no network ceiling measured" in txt
    assert s["warnings"] == [io_tune.FLOOR_NONE] and "WARNING: " + io_tune.FLOOR_NONE in txt
    # no floor asked for: nothing to warn about
    out3 = tmp_path / "out3"
    assert io_tune.main(args + ["--out", str(out3), "--no-floor"]) == 0
    assert json.load(open(out3 / "summary.json"))["warnings"] == []


def test_a_ring_over_the_available_ram_is_an_error_row(tmp_path, monkeypatch):
    """the ring must fit in the available RAM with --mem-margin kept free"""
    data = _corpus(tmp_path)
    o = tmp_path / "fits"
    assert io_tune.main([str(data), "--column", "emb", "--recursive", "--out", str(o),
                         "--prefetch", "2", "--conc", "16", "--passes", "1", "--no-floor"]) == 0
    ring = json.load(open(o / "summary.json"))["sweep"][0]["ring_GB"] * 1e9
    # fits in MemAvailable, but not in the 85 % of it the margin leaves
    monkeypatch.setattr(io_tune, "mem_available_bytes", lambda: int(ring / 0.9))
    out = tmp_path / "out"
    assert io_tune.main([str(data), "--column", "emb", "--recursive", "--out", str(out),
                         "--prefetch", "2", "--conc", "16", "--passes", "1",
                         "--no-floor"]) == 0
    rows = list(csv.DictReader(open(out / "sweep.csv")))
    assert len(rows) == 1 and all("MemoryError" in r["error"] and "ring" in r["error"] for r in rows)
    s = json.load(open(out / "summary.json"))
    assert s["recommended"] is None


def test_the_order_is_seeded_random_and_recorded(tmp_path):
    data = _corpus(tmp_path)
    got = []
    for i in range(2):
        out = tmp_path / f"o{i}"
        assert io_tune.main([str(data), "--column", "emb", "--recursive", "--out", str(out),
                             "--prefetch", "1", "2", "3", "--conc", "8", "16", "--passes", "1",
                             "--warmup-files", "0", "--seed", "7", "--point", "4", "8", "1"]) == 0
        got.append(json.load(open(out / "summary.json")))
    a, b = got
    assert a["seed"] == 7 and a["sweep_order"] == b["sweep_order"] and a["floor_order"] == b["floor_order"]
    want = sorted([[p, c, 16] for p in (1, 2, 3) for c in (8, 16)] + [[4, 8, 1]])
    assert sorted(a["sweep_order"]) == want and a["sweep_order"] != want
    assert sorted(a["floor_order"]) == [1, 2, 3, 4] and a["floor_order"] != [1, 2, 3, 4]
    # the order the settings ran in is the recorded one, floor included
    rows = list(csv.DictReader(open(tmp_path / "o0" / "sweep.csv")))
    assert [[int(r["prefetch"]), int(r["conc"]), int(r["part_mib"])] for r in rows] == a["sweep_order"]
    rows = list(csv.DictReader(open(tmp_path / "o0" / "floor.csv")))
    assert [int(r["files_in_flight"]) for r in rows if r["pass"] == "0"] == a["floor_order"]
    # with no seed one is drawn and recorded
    out = tmp_path / "o2"
    assert io_tune.main([str(data), "--column", "emb", "--recursive", "--out", str(out),
                         "--prefetch", "1", "--conc", "8", "--passes", "1", "--no-floor"]) == 0
    assert isinstance(json.load(open(out / "summary.json"))["seed"], int)


class _SlowClient(_FakeClient):
    """Reads take a while; counts the reads in flight per object at once."""
    def __init__(self):
        super().__init__()
        self.lock, self.now, self.peak = threading.Lock(), {}, {}

    def read_ranges_into(self, url, buf, ranges, if_match=None):
        with self.lock:
            self.now[url] = self.now.get(url, 0) + 1
            self.peak[url] = max(self.peak.get(url, 0), self.now[url])
        time.sleep(0.02)
        try:
            return super().read_ranges_into(url, buf, ranges, if_match)
        finally:
            with self.lock:
                self.now[url] -= 1


def test_the_floor_keeps_two_ranges_in_flight_per_object():
    """the next range of an object is already streaming while the current one completes: no
    gap between ranges, so large objects are not under-read"""
    files = [FileRef(f"/o{i}", 8 * 2**20) for i in range(3)]
    c = _SlowClient()
    io_tune.floor_one(files, {r.path: r.path for r in files}, c, 3, 3, 1, 1, None)
    assert all(c.peak[r.path] == io_tune.BUFFERS_PER_THREAD for r in files), c.peak
    # and never more than that: two buffers per thread is the memory bound
    assert max(c.peak.values()) <= io_tune.BUFFERS_PER_THREAD


def test_the_floor_checks_all_its_buffers_against_the_available_ram(monkeypatch):
    files = [FileRef(f"/o{i}", 4 * 2**20) for i in range(4)]
    url = {r.path: r.path for r in files}
    one = io_tune.floor_buffer_bytes(4, 4, 2**20, 4 * 2**20)    # one part each
    # room for one buffer per thread, not two: refused
    monkeypatch.setattr(io_tune, "mem_available_bytes", lambda: int(4 * one / 0.85) + 1)
    with pytest.raises(MemoryError, match="floor buffers 8 x"):
        io_tune.floor_one(files, url, _FakeClient(), 4, 4, 1, 1, None)
    # room for both (the margin kept): runs
    monkeypatch.setattr(io_tune, "mem_available_bytes", lambda: int(8 * one / 0.85) + 1)
    assert io_tune.floor_one(files, url, _FakeClient(), 4, 4, 1, 1, None)


def test_the_floor_never_runs_more_downloads_than_objects():
    files = [FileRef(f"/o{i}", 2**20) for i in range(3)]
    rows = io_tune.floor_one(files, {r.path: r.path for r in files}, _FakeClient(), 8, 8, 1, 1,
                             None)
    assert rows[0]["files_in_flight"] == 3 and rows[0]["buffers"] == 3 * io_tune.BUFFERS_PER_THREAD


def test_a_floor_whose_client_cannot_be_made_is_error_rows(monkeypatch):
    def broken(*a):
        raise OSError("no client")
    monkeypatch.setattr(io_tune.sources, "native_client", broken)
    monkeypatch.setattr(io_tune, "native_url", lambda fs, p: (p, None))
    rows = io_tune.floor([FileRef("/a", 1)], None, [2, 1], 1, 1, 1, None, None)
    assert [r["files_in_flight"] for r in rows] == [2, 1] and all("no client" in r["error"] for r in rows)


def test_a_setting_that_fails_part_way_is_never_recommended(tmp_path, monkeypatch):
    """its earlier passes are not a result: the setting counts as failed"""
    data = _corpus(tmp_path)
    calls = {"n": 0}
    real = io_tune.drain

    def drain(src, files, n_files=None, *rest):
        if n_files is None and src.window == 1:
            calls["n"] += 1
            if calls["n"] == 3:
                raise RuntimeError("reader died on pass 3")
        return real(src, files, n_files, *rest)
    monkeypatch.setattr(io_tune, "drain", drain)
    out = tmp_path / "out"
    assert io_tune.main([str(data), "--column", "emb", "--recursive", "--out", str(out),
                         "--no-floor", "--prefetch", "1", "2", "--conc", "4", "--part-mib", "1",
                         "--passes", "3", "--warmup-files", "0", "--seed", "1"]) == 0
    s = json.load(open(out / "summary.json"))
    assert [t["prefetch"] for t in s["sweep"]] == [2] and s["recommended"]["prefetch"] == 2
    assert "1 setting(s) failed" in open(out / "summary.txt").read()


def test_recommend_only_counts_settings_with_every_pass():
    t = [dict(_t(1, 512, 3.0), n=2), dict(_t(2, 512, 2.0), n=3)]
    for x in t:
        x.setdefault("n", 3)
    assert io_tune.recommend(t, None, 0.03, passes=3)[0]["prefetch"] == 2
    assert io_tune.recommend(t, None, 0.03)[0]["prefetch"] == 1


def test_the_file_count_gives_two_waves_of_the_largest_in_flight_floor_included(tmp_path):
    data = _corpus(tmp_path, per=5)                  # 10 files
    out = tmp_path / "out"
    assert io_tune.main([str(data), "--column", "emb", "--recursive", "--out", str(out),
                         "--prefetch", "1", "--floor-files", "4", "--conc", "4", "--part-mib", "1",
                         "--passes", "1", "--warmup-files", "0", "--min-pass-s", "1e-9",
                         "--line-gbps", "1"]) == 0
    s = json.load(open(out / "summary.json"))
    assert s["files"] == 8 and "at least 8 files" in s["files_rule"]


def test_the_floor_runs_at_the_largest_gets_and_part_size(tmp_path):
    data = _corpus(tmp_path)
    out = tmp_path / "out"
    assert io_tune.main([str(data), "--column", "emb", "--recursive", "--out", str(out),
                         "--prefetch", "1", "--conc", "8", "16", "--part-mib", "1", "2",
                         "--passes", "1", "--warmup-files", "0"]) == 0
    rows = list(csv.DictReader(open(out / "floor.csv")))
    assert {(r["conc"], r["part_mib"]) for r in rows} == {("16", "2")}


def test_a_setting_short_of_its_passes_is_never_recommended(tmp_path, monkeypatch):
    """a setting with fewer timed passes than asked (and no error row) is not a full result"""
    data = _corpus(tmp_path)
    real = io_tune.sweep_one

    def one(cfg, *a):
        rows = real(cfg, *a)
        return rows[:-1] if cfg["prefetch"] == 1 else rows
    monkeypatch.setattr(io_tune, "sweep_one", one)
    out = tmp_path / "out"
    assert io_tune.main([str(data), "--column", "emb", "--recursive", "--out", str(out),
                         "--no-floor", "--prefetch", "1", "2", "--conc", "4", "--part-mib", "1",
                         "--passes", "2", "--warmup-files", "0", "--within", "0.99"]) == 0
    assert json.load(open(out / "summary.json"))["recommended"]["prefetch"] == 2


def test_a_setting_is_reported_in_the_experiments_own_knobs():
    """readers -> io.files_in_flight (nova-bf io_workers), ring slots -> io.window_per_reader x
    readers; slots that are not a whole multiple of the readers have no io form"""
    k = io_tune.experiment_knobs({"prefetch": 64, "workers": 32, "conc": 512, "part_mib": 16})
    assert k == {"files_in_flight": 32, "slots": 64, "window_per_reader": 2}
    # workers above the slots: the readers are the slots (as ParquetSource caps them)
    assert io_tune.experiment_knobs({"prefetch": 8, "workers": 64})["files_in_flight"] == 8
    # no workers recorded: one reader per slot
    assert io_tune.experiment_knobs({"prefetch": 8}) == \
        {"files_in_flight": 8, "slots": 8, "window_per_reader": 1}
    assert io_tune.experiment_knobs({"prefetch": 48, "workers": 32})["window_per_reader"] is None
    lines = io_tune.knob_lines({"prefetch": 64, "workers": 32, "conc": 512, "part_mib": 16}, "total")
    assert lines[0] == ("  experiment io: files_in_flight: 32, window_per_reader: 2, gets: 512, "
                        "part_mib: 16")
    assert "--prefetch 64 --workers 32 " in lines[1]
    assert "io_workers: 32," in lines[2] and "2 x io_workers = 64 files" in lines[2]
    bad = io_tune.knob_lines({"prefetch": 48, "workers": 32, "conc": 512, "part_mib": 16}, "total")
    assert "NOT EXPRESSIBLE" in bad[0] and "48 ring slots over 32 readers" in bad[0]
    assert "--prefetch 48 --workers 32 " in bad[1] and "io_workers: 32," in bad[2]


def test_a_point_with_a_window_runs_that_many_slots_per_reader(tmp_path):
    data = _corpus(tmp_path)
    out = tmp_path / "o"
    assert io_tune.main([str(data), "--column", "emb", "--recursive", "--out", str(out),
                         "--prefetch", "1", "--conc", "8", "--passes", "1", "--no-floor",
                         "--warmup-files", "0", "--point", "2", "8", "16", "2"]) == 0
    s = json.load(open(out / "summary.json"))
    got = {(t["prefetch"], t["workers"], t["readers"]) for t in s["sweep"]}
    assert got == {(1, 1, 1), (4, 2, 2)}
    with pytest.raises(SystemExit):
        io_tune.main([str(data), "--out", str(tmp_path / "x"), "--point", "2", "8"])
    with pytest.raises(SystemExit):
        io_tune.main([str(data), "--out", str(tmp_path / "x"), "--point", "2", "8", "16", "0"])


# ---------------------------------------------------------------- nova-bf's own reader
NB_CFG = """
corpus: {path: ${NOVABF_CORPUS}, dense_column: emb}
queries: {path: /nonexistent/q.parquet, dense_column: emb}
output: {path: /nonexistent/out}
params:
  io_workers: IO_WORKERS
  rust_fetch_concurrency: ${NOVABF_RUST_FETCH_CONC:-512}
  rust_fetch_part_mib: ${NOVABF_RUST_FETCH_PART_MIB:-16}
  cpu_thread_count: 2
searches: [{name: s, vector_type: dense, metric: cosine, k: 5}]
"""


def _nb_cfg(tmp_path, io_workers="${NOVABF_IO_WORKERS:-64}"):
    p = tmp_path / "nb.yaml"
    p.write_text(NB_CFG.replace("IO_WORKERS", io_workers))
    return p


def _novabf_args(data, out, cfg, *extra):
    return [str(data), "--column", "emb", "--recursive", "--out", str(out), "--conc", "16",
            "--passes", "2", "--warmup-files", "1", "--no-floor", "--novabf-config", str(cfg),
            *extra]


@pytest.mark.slow
def test_novabf_reads_the_same_files_through_its_own_reader(tmp_path):
    """every setting (--novabf-points all): nova-bf's knobs from the setting, the whole corpus
    each pass, its passes after fresh harness passes at exactly that setting (never both at
    once), and compared with those; no torch, nothing left naming the files"""
    pytest.importorskip("nova_bf.compute")
    data = _corpus(tmp_path)
    out = tmp_path / "out"
    assert io_tune.main(_novabf_args(data, out, _nb_cfg(tmp_path), "--prefetch", "1", "2",
                                     "--point", "1", "16", "16", "2",
                                     "--novabf-points", "all")) == 0
    rows = list(csv.DictReader(open(out / "sweep.csv")))
    by = {}
    for r in rows:
        by.setdefault(r["system"], []).append(r)
    assert len(by["harness"]) == len(by["harness_paired"]) == len(by["novabf"]) == 6
    nb = by["novabf"]
    assert all(r["rows"] == "1200" and r["fallbacks"] == "0" and r["torch_imported"] == "False"
               and float(r["first_block_s"]) > 0 for r in nb)
    # rust_fetch's decode counters for each pass: every pass decoded pages of its own
    pages = ("rust_fetch_pages_in_place", "rust_fetch_pages_via_scratch",
             "rust_fetch_pages_uncompressed")
    assert all(sum(int(r[k]) for k in pages) > 0 and int(r["rust_fetch_peak_decodes"]) >= 1
               for r in nb)
    # per setting: the harness's passes, then nova-bf's (pass start times)
    for key in {(r["prefetch"], r["workers"]) for r in nb}:
        seq = sorted((float(r["started"]), r["system"], r["pass"])
                     for r in by["harness_paired"] + nb if (r["prefetch"], r["workers"]) == key)
        assert [(x[1], x[2]) for x in seq] == [("harness_paired", "0"), ("harness_paired", "1"),
                                               ("novabf", "0"), ("novabf", "1")]
    s = json.load(open(out / "summary.json"))
    t = {(x["prefetch"], x["workers"]): x for x in s["novabf"]["table"]}
    assert set(t) == {(1, 1), (2, 2), (2, 1)}               # 1 reader with 2 ring slots too
    assert t[(2, 1)]["io_workers"] == 1 and t[(2, 1)]["novabf_window"] == 2
    paired = [r for r in by["harness_paired"]]
    for (p, w), x in t.items():
        assert x["n"] == 2 and (x["harness"]["prefetch"], x["harness"]["workers"]) == (p, w)
        mine = [float(r["GBps"]) for r in paired if (r["prefetch"], r["workers"]) == (str(p), str(w))]
        assert x["harness"]["GBps"] == pytest.approx(sorted(mine)[0] / 2 + sorted(mine)[1] / 2)
        assert x["pct_of_harness"] == pytest.approx(x["GBps"] / x["harness"]["GBps"])
        assert x["process_cores"] >= 0 and x["mem_peak_GB"] > 0
    # the recommendation comes from the sweep's own rows only
    assert len(s["sweep"]) == 3 and all(x["n"] == 2 for x in s["sweep"])
    assert all(x["first_block_s"] for x in s["sweep"])
    txt = open(out / "summary.txt").read()
    assert "never both at once" in txt and "nova-bf io_workers 1 (window 2 files)" in txt
    assert "upper bound of nova-bf's read speed inside a search" in txt
    assert not list(out.glob("novabf_files*"))


@pytest.mark.slow
def test_novabf_runs_at_the_recommended_setting_by_default(tmp_path):
    pytest.importorskip("nova_bf.compute")
    data = _corpus(tmp_path)
    out = tmp_path / "out"
    # seed 1 runs the 2-reader setting first: the recommendation is the 1-reader one
    assert io_tune.main(_novabf_args(data, out, _nb_cfg(tmp_path), "--prefetch", "1", "2",
                                     "--gpu-rate", "0.000001", "--seed", "1")) == 0
    s = json.load(open(out / "summary.json"))
    (t,) = s["novabf"]["table"]
    rec = s["recommended"]
    assert [t[k] for k in io_tune.SETTING_KEYS] == [rec[k] for k in io_tune.SETTING_KEYS]
    assert t["io_workers"] == rec["readers"] == 1
    out2 = tmp_path / "out2"
    assert io_tune.main(_novabf_args(data, out2, _nb_cfg(tmp_path), "--prefetch", "1",
                                     "--novabf-points", "none")) == 0
    assert json.load(open(out2 / "summary.json"))["novabf"]["table"] == []
    rows = list(csv.DictReader(open(out2 / "sweep.csv")))
    assert {r["system"] for r in rows} == {"harness"}


def test_a_config_that_ignores_the_io_variables_is_an_error_row(tmp_path):
    """nova-bf at its config's own io_workers is not the setting: never compared; the harness
    passes it was paired with still run"""
    pytest.importorskip("nova_bf.compute")
    data = _corpus(tmp_path)
    out = tmp_path / "out"
    assert io_tune.main(_novabf_args(data, out, _nb_cfg(tmp_path, "3"), "--prefetch", "2",
                                     "--novabf-points", "all")) == 0
    s = json.load(open(out / "summary.json"))
    (f,) = s["novabf"]["failed"]
    assert s["novabf"]["table"] == [] and "does not take" in f["error"] and "'readers': 3" in f["error"]
    assert "1 nova-bf setting(s) failed" in open(out / "summary.txt").read()
    rows = list(csv.DictReader(open(out / "sweep.csv")))
    assert sum(r["system"] == "harness_paired" and not r.get("error") for r in rows) == 2
    assert not list(out.glob("novabf_files*"))


def test_novabf_env_sets_only_the_variables_the_config_takes():
    text = "a: ${NOVABF_IO_WORKERS:-4}\nb: ${NOVABF_CORPUS}"
    env = io_tune.novabf_env(text, {"readers": 8, "conc": 512, "part_mib": 16}, "/c", "emb",
                             base={"NOVABF_RUST_FETCH_CONC": "1"})
    assert env == {"NOVABF_IO_WORKERS": "8", "NOVABF_CORPUS": "/c", "NOVABF_RUST_FETCH_CONC": "1"}
    # a corpus the caller set (bench tune: the experiment's) is kept
    env = io_tune.novabf_env(text, {"readers": 8, "conc": 512, "part_mib": 16}, "/c", "emb",
                             base={"NOVABF_CORPUS": "/exp"})
    assert env["NOVABF_CORPUS"] == "/exp"


def _row(system, p, w, gbps, i=0):
    r = {"system": system, "prefetch": p, "workers": w, "conc": 16, "part_mib": 16,
         "GBps": gbps, "wall_s": 1.0, "pass": i}
    if system == "novabf":
        r.update({"io_workers": w, "novabf_window": 2 * w, "files_per_s": 1.0,
                  "process_cores": 1.0, "first_block_s": 0.1, "fallbacks": 0})
    else:
        r.update({"readers": w, "ring_GB": 0.1, "reader_cores": 1.0, "files_per_s": 1.0,
                  "first_block_s": 0.1})
    return r


def test_novabf_is_flagged_when_more_than_within_below_its_paired_harness():
    """beside the harness passes at exactly its setting (not another ring size)"""
    paired = [_row("harness_paired", 2, 2, 2.0), _row("harness_paired", 2, 2, 2.0, 1),
              _row("harness_paired", 4, 2, 9.0), _row("harness_paired", 8, 4, 9.0)]
    nb = [_row("novabf", 2, 2, 1.95), _row("novabf", 2, 2, 1.94, 1),
          _row("novabf", 8, 4, 8.6), _row("novabf", 1, 1, 1.0)]
    nbt = {(t["prefetch"], t["workers"]): t for t in io_tune.novabf_table(nb, paired, 10.0, 0.03)}
    assert nbt[(2, 2)]["harness"]["GBps"] == 2.0 and not nbt[(2, 2)]["below"]   # >= 0.97 x 2
    assert nbt[(2, 2)]["GBps"] == pytest.approx(1.945)
    assert nbt[(8, 4)]["below"] and nbt[(8, 4)]["pct_of_harness"] == pytest.approx(8.6 / 9.0)
    assert nbt[(1, 1)]["harness"] is None and not nbt[(1, 1)]["below"]
    assert nbt[(2, 2)]["pct_of_ceiling"] == pytest.approx(0.1945)
    w = io_tune.novabf_warnings(list(nbt.values()), 0.03)
    assert len(w) == 1 and "8 ring slots / 4 readers / 16 GETs / 16 MiB" in w[0]
    lines = io_tune.novabf_lines(list(nbt.values()), 0.03)
    assert sum("BELOW THE HARNESS" in x for x in lines) == 1
    assert any("harness no harness passes" in x for x in lines)
    assert any("nova-bf io_workers 4 (window 8 files)" in x for x in lines)


@pytest.mark.slow
@pytest.mark.parametrize("var,val,says", [("NOVA_BF_RUST_FETCH_CONC", "7", "'conc': 7"),
                                          ("NOVA_BF_RUST_FETCH_DENSE", "0", "dense False")])
def test_an_inherited_rust_fetch_override_is_an_error_row(tmp_path, monkeypatch, var, val, says):
    """the settings nova-bf RESOLVED are checked, so an environment override the config cannot
    see (or the native dense read off) is never compared as the setting"""
    pytest.importorskip("nova_bf.compute")
    monkeypatch.setenv(var, val)
    data = _corpus(tmp_path)
    out = tmp_path / "out"
    assert io_tune.main(_novabf_args(data, out, _nb_cfg(tmp_path), "--prefetch", "1",
                                     "--novabf-points", "all")) == 0
    s = json.load(open(out / "summary.json"))
    (f,) = s["novabf"]["failed"]
    assert s["novabf"]["table"] == [] and says in f["error"] and "NOVA_BF_RUST_FETCH_" in f["error"]


def test_the_harness_releases_its_readers_and_ring_before_novabf_starts(tmp_path, monkeypatch):
    """nova-bf's pass starts only once the paired harness's reader processes are reaped and its
    shared-memory ring is unlinked, after all of the harness's timed passes: the two never hold
    memory at the same time"""
    from bench.data import sources
    made, seen = [], []
    real_source = io_tune.ParquetSource

    def make(*a, **kw):
        src = real_source(*a, **kw)
        real_start = src.start

        def start():
            real_start()
            procs = [e[0] for e in src._procs.procs if e is not None]
            made.append({"src": src, "procs": procs, "prefix": src.shm_prefix,
                         "segments": glob.glob(sources._shm_path(src.shm_prefix) + "*")})
        src.start = start
        return src
    monkeypatch.setattr(io_tune, "ParquetSource", make)

    class Child:
        def __init__(self, cfg, a, files, footers, iface):
            h = made[-1]
            seen.append({"closed": h["src"]._procs is None,
                         "alive": [p.pid for p in h["procs"] if p.is_alive()],
                         "segments": glob.glob(sources._shm_path(h["prefix"]) + "*"),
                         "had": (len(h["procs"]), len(h["segments"]))})
            self.cfg = cfg

        def one_pass(self, p, harness_row=None):
            seen[-1].setdefault("harness_passes", []).append(harness_row["pass"])

        def close(self, passes):
            return [{**self.cfg, "system": "novabf", "error": "stub"}]
    monkeypatch.setattr(io_tune, "NovabfChild", Child)
    data = _corpus(tmp_path)
    out = tmp_path / "out"
    assert io_tune.main(_novabf_args(data, out, _nb_cfg(tmp_path), "--prefetch", "2",
                                     "--novabf-points", "all")) == 0
    (x,) = seen
    assert x["had"][0] > 0 and x["had"][1] > 0           # the harness had readers and a ring
    assert x["closed"] and x["alive"] == [] and x["segments"] == []
    assert x["harness_passes"] == [0, 1]                 # every harness pass ran first


def test_a_harness_that_keeps_its_memory_gets_no_novabf_pass(tmp_path, monkeypatch):
    """a reader or ring segment outliving the harness's close: an error row each side, and
    nova-bf is never started"""
    monkeypatch.setattr(io_tune, "release", lambda src: (src.close(), ["reader pid 1"])[1])
    started = []
    monkeypatch.setattr(io_tune, "NovabfChild", lambda *a, **k: started.append(1))
    data = _corpus(tmp_path)
    out = tmp_path / "out"
    assert io_tune.main(_novabf_args(data, out, _nb_cfg(tmp_path), "--prefetch", "2",
                                     "--novabf-points", "all")) == 0
    assert started == []
    rows = list(csv.DictReader(open(out / "sweep.csv")))
    assert any(r["system"] == "harness_paired" and "still held" in r["error"] for r in rows)
    assert any(r["system"] == "novabf" and "not released" in r["error"] for r in rows)


def test_a_hung_child_is_killed_and_the_tune_goes_on(tmp_path, monkeypatch):
    """no record within the start deadline: killed at once, an error row"""
    from types import SimpleNamespace
    monkeypatch.setattr(io_tune, "NOVABF_READ_CMD", [sys.executable, "-c",
                                                     "import time; time.sleep(600)"])
    monkeypatch.setattr(io_tune, "NB_START_TIMEOUT_S", 1)
    monkeypatch.setattr(io_tune, "NB_CLOSE_TIMEOUT_S", 30)
    cfg = tmp_path / "nb.yaml"
    cfg.write_text("x: 1\n")
    a = SimpleNamespace(out=str(tmp_path), novabf_config=str(cfg), corpus="c", column="emb",
                        warmup_files=0)
    files = [FileRef("f.parquet", 1)]
    t0 = time.monotonic()
    ch = io_tune.NovabfChild({"prefetch": 1, "workers": 1, "conc": 8, "part_mib": 1}, a, files,
                             {"f.parquet": SimpleNamespace(column_bytes=1)}, None)
    ch.one_pass(0)
    (row,) = ch.close(1)
    assert time.monotonic() - t0 < 10 and ch.proc.poll() is not None
    assert "TimeoutError" in row["error"] and "settings" in row["error"]
    assert not list(tmp_path.glob("novabf_files*"))


@pytest.mark.slow
def test_a_pass_past_its_deadline_is_an_error_row(tmp_path, monkeypatch):
    pytest.importorskip("nova_bf.compute")
    monkeypatch.setattr(io_tune, "NB_PASS_TIMEOUT_MIN_S", 0)
    monkeypatch.setattr(io_tune, "NB_PASS_TIMEOUT_X", 0)
    data = _corpus(tmp_path)
    out = tmp_path / "out"
    assert io_tune.main(_novabf_args(data, out, _nb_cfg(tmp_path), "--prefetch", "1",
                                     "--novabf-points", "all")) == 0
    s = json.load(open(out / "summary.json"))
    (f,) = s["novabf"]["failed"]
    assert "no pass record" in f["error"]
    rows = list(csv.DictReader(open(out / "sweep.csv")))
    assert sum(r["system"] == "harness_paired" and not r.get("error") for r in rows) == 2


# ---------------------------------------------------------------- sparse and multivector
def _codec_corpus(root, modality, shards=2, per=2, rows=120):
    """A sharded corpus of one sparse struct<indices, values> or multivector list<list<float>>
    column, rows of varying length (empty ones included), two row groups a file; returns
    (data dir, {path: the column as python lists})."""
    rng = np.random.default_rng(5)
    want = {}
    for s in range(shards):
        os.makedirs(root / f"data/{s:03d}", exist_ok=True)
        for f in range(per):
            if modality == "sparse":
                col = [{"indices": sorted(rng.choice(5000, k, replace=False).tolist()),
                        "values": rng.random(k, dtype=np.float32).tolist()}
                       for k in rng.integers(0, 12, rows)]
                typ = pa.struct([("indices", pa.list_(pa.int32())),
                                 ("values", pa.list_(pa.float32()))])
            else:
                col = [rng.standard_normal((t, 8), dtype=np.float32).tolist()
                       for t in rng.integers(0, 6, rows)]
                typ = pa.list_(pa.list_(pa.float32()))
            path = str(root / f"data/{s:03d}/f{f}.parquet")
            pq.write_table(pa.table({"id": [f"{s}-{f}-{i}" for i in range(rows)],
                                     "vec": pa.array(col, typ)}), path, row_group_size=rows // 2)
            want[path] = col
    return root / "data", want


def _as_lists(modality, x):
    """A packed block's rows as python lists (the harness engines' input, decoded)."""
    if modality == "sparse":
        c = sparse.unpack(x)
        return [{"indices": c.indices[c.indptr[i]:c.indptr[i + 1]].tolist(),
                 "values": c.values[c.indptr[i]:c.indptr[i + 1]].tolist()}
                for i in range(c.n_rows)]
    r = multivec.unpack(x)
    return [r.tokens[r.offsets[i]:r.offsets[i + 1]].tolist() for i in range(r.n_rows)]


from bench.data.formats import multivector as multivec  # noqa: E402
from bench.data.formats import sparse  # noqa: E402


@pytest.mark.parametrize("modality", ["sparse", "multivector"])
def test_the_sweep_times_the_modalitys_own_harness_read(tmp_path, monkeypatch, modality):
    """the source is built as a GPU leg of that modality builds it (its codec, the stored
    dtype), and every timed pass hands the consumer exactly the rows and values in the files,
    in order; rows and bytes are counted per row, not per packed byte"""
    data, want = _codec_corpus(tmp_path, modality)
    seen, passes = [], []
    real_source = io_tune.ParquetSource

    def make(*a, **kw):
        seen.append((a, kw))
        src = real_source(*a, **kw)
        real_iter = src._iter_processes

        def recorded(files=None, ctl=None):
            got = []
            passes.append(got)
            for b in real_iter(files, ctl):
                got.append((b.path, _as_lists(modality, b.vectors)))   # before the slot is reused
                yield b
        src._iter_processes = recorded
        return src
    monkeypatch.setattr(io_tune, "ParquetSource", make)
    out = tmp_path / "out"
    assert io_tune.main([str(data), "--column", "vec", "--modality", modality, "--recursive",
                         "--out", str(out), "--prefetch", "2", "--conc", "16", "--passes", "2",
                         "--warmup-files", "1", "--no-floor", "--extra-slots", "2"]) == 0
    (a, kw), = seen
    assert a[4] is None and kw["codec"] is io_tune.CODECS[modality]
    assert kw["codec"] is {"sparse": sparse.CODEC, "multivector": multivec.CODEC}[modality]
    assert len(passes) == 3 and len(passes[0]) == 1                 # the warm-up file, then 2 passes
    for p in passes[1:]:
        assert [path for path, _ in p] == sorted(want)              # every file, in order
        for path, rows in p:
            if modality == "sparse":
                assert rows == [{"indices": r["indices"],
                                 "values": pytest.approx(r["values"])} for r in want[path]]
            else:
                assert rows == want[path]
    rows = list(csv.DictReader(open(out / "sweep.csv")))
    assert [int(r["rows"]) for r in rows] == [480, 480]             # 4 files x 120 rows
    s = json.load(open(out / "summary.json"))
    assert s["modality"] == modality and s["column"] == "vec"
    # the ring: 2 in flight + 1 held + 2 overlap slots of the largest packed block
    foot = {p: io_tune.read_footer(*io_tune.list_parquet(str(data), recursive=True)[:1], p, "vec")
            for p in want}
    block = max(io_tune.CODECS[modality].block_bytes(f, None) for f in foot.values())
    assert s["sweep"][0]["ring_GB"] == pytest.approx(5 * block / 1e9)
    assert float(rows[0]["column_bytes"]) == sum(f.column_bytes for f in foot.values())
    txt = open(out / "summary.txt").read()
    key = io_tune.NOVABF_NATIVE_KEY[modality]   # sparse: rust_fetch_sparse; multivector: _columns
    assert txt.startswith(f"{modality} corpus ") and f"rust_fetch_{key}: true" in txt


def test_a_column_of_another_modality_is_refused(tmp_path):
    data, _ = _codec_corpus(tmp_path, "sparse")
    with pytest.raises(SystemExit, match="not a multivector column"):
        io_tune.main([str(data), "--column", "vec", "--modality", "multivector", "--recursive",
                      "--out", str(tmp_path / "o"), "--no-floor"])
    dense = _corpus(tmp_path / "d")
    with pytest.raises(SystemExit, match="not a sparse column"):
        io_tune.main([str(dense), "--column", "emb", "--modality", "sparse", "--recursive",
                      "--out", str(tmp_path / "o2"), "--no-floor"])


def _dense_src(prefetch, pool, cpus=32):
    """A dense ParquetSource's reader layout (process readers) without starting it."""
    from types import SimpleNamespace
    downloads, readers, window = sources.reader_layout(prefetch, prefetch, 100)
    cpu, io = sources.reader_pool_threads(cpus, 0, downloads, pool)
    block = 1_200_000 * 1024 * 2
    return SimpleNamespace(codec=None, reader="process", readers=readers, downloads=downloads,
                           window=window, extra_slots=0, reader_pa_threads=(cpu, io),
                           max_block_bytes=lambda: block)


def test_dense_readers_memory_accepts_and_refuses(monkeypatch):
    """a synthetic, realistically sized dense corpus (1.2M rows of 1024-D fp16 per file in 12
    Snappy row groups of 200 MB) on 100 GB of MemAvailable, 15 % kept free: 16 readers
    splitting 32 CPUs fit; 16 readers that may each decode on all 32 do not. Each reader
    process holds 8 chunks downloading, one waiting (its 256 MiB backlog share), its decoding
    ones, and 64 MiB of scratch per decoding chunk."""
    big = sources.Footer(1_200_000, 12, 12 * 200_000_000, 1024, "halffloat", 16, 100_000,
                         "list", "SNAPPY")
    footers = {"a": big, "b": sources.Footer(100, 1, 400_000, 1024, "halffloat", 16, 100,
                                             "list", "SNAPPY")}
    c, scratch, ring = 200_000_000, 64 << 20, 17 * 1_200_000 * 1024 * 2
    room = 0.85 * 100e9
    split, full = _dense_src(16, "split"), _dense_src(16, "full")
    # split: 2 decode threads each
    assert io_tune.reader_transient_bytes(split, footers) == 16 * ((8 + 1 + 2) * c + 2 * scratch)
    assert io_tune.ring_bytes(split, 100) == ring
    assert ring + io_tune.reader_transient_bytes(split, footers) <= room
    # full: every chunk of the file may decode at once
    assert io_tune.reader_transient_bytes(full, footers) == 16 * (12 * c + 12 * scratch)
    assert ring + io_tune.reader_transient_bytes(full, footers) > room
    # the inline reader: rust_fetch's defaults (a decode thread per usable CPU)
    monkeypatch.setattr(sources, "usable_cpu_count", lambda: 4)
    inline = _dense_src(16, "split")
    inline.reader = "inline"
    assert io_tune.reader_transient_bytes(inline, footers) == 12 * c + 4 * scratch


def test_the_readers_decode_memory_counts_against_the_available_ram(tmp_path, monkeypatch):
    """a codec column's readers hold the fetched chunks and the decoded table besides the ring:
    a setting whose ring fits but whose readers do not is an error row"""
    data, _ = _codec_corpus(tmp_path, "multivector")
    o = tmp_path / "fits"
    args = [str(data), "--column", "vec", "--modality", "multivector", "--recursive",
            "--prefetch", "2", "--conc", "16", "--passes", "1", "--no-floor"]
    assert io_tune.main(args + ["--out", str(o)]) == 0
    ring = json.load(open(o / "summary.json"))["sweep"][0]["ring_GB"] * 1e9
    monkeypatch.setattr(io_tune, "mem_available_bytes", lambda: int(ring / 0.8))
    out = tmp_path / "out"
    assert io_tune.main(args + ["--out", str(out)]) == 0
    (r,) = list(csv.DictReader(open(out / "sweep.csv")))
    assert "MemoryError" in r["error"] and "readers" in r["error"]


NB_CODEC_CFG = """
corpus: {path: ${NOVABF_CORPUS}, COLKEY: ${NOVABF_VCOL}, id_column: id}
queries: {path: /nonexistent/q.parquet, COLKEY: vec}
output: {path: /nonexistent/out}
params:
  io_workers: ${NOVABF_IO_WORKERS:-4}
  rust_fetch_columns: true
  rust_fetch_concurrency: ${NOVABF_RUST_FETCH_CONC:-512}
  rust_fetch_part_mib: ${NOVABF_RUST_FETCH_PART_MIB:-16}
  cpu_thread_count: 2
searches: [{name: s, vector_type: VT, metric: dot, k: 5}]
"""


def _nb_codec_cfg(tmp_path, vt):
    p = tmp_path / f"nb_{vt}.yaml"
    p.write_text(NB_CODEC_CFG.replace("COLKEY", f"{vt}_column").replace("VT", vt))
    return p


@pytest.mark.slow
@pytest.mark.parametrize("modality", ["sparse", "multivector"])
def test_novabf_reads_the_modalitys_column_through_its_own_reader(tmp_path, monkeypatch, modality):
    """nova-bf's read pass at the setting: its configured column (and id column) through the
    native column download, every row of every file, no fallback, no torch; the same config
    for another modality's column is an error row, never compared"""
    pytest.importorskip("nova_bf.compute")
    data, _ = _codec_corpus(tmp_path, modality)
    out = tmp_path / "out"
    assert io_tune.main([str(data), "--column", "vec", "--modality", modality, "--recursive",
                         "--out", str(out), "--conc", "16", "--prefetch", "2", "--passes", "2",
                         "--warmup-files", "1", "--no-floor",
                         "--novabf-config", str(_nb_codec_cfg(tmp_path, modality))]) == 0
    rows = [r for r in csv.DictReader(open(out / "sweep.csv")) if r["system"] == "novabf"]
    assert len(rows) == 2 and all(
        r["rows"] == "480" and r["fallbacks"] == "0" and r["torch_imported"] == "False"
        and r["rust_fetch_columns"] == "True" and not r.get("error") for r in rows)
    (t,) = json.load(open(out / "summary.json"))["novabf"]["table"]
    assert t["io_workers"] == 2 and t["harness"]["GBps"] > 0
    # a config searching the other modality reads another column: an error row
    other = {"sparse": "multivector", "multivector": "sparse"}[modality]
    out2 = tmp_path / "out2"
    monkeypatch.setenv("NOVABF_VCOL", "id")
    assert io_tune.main([str(data), "--column", "vec", "--modality", modality, "--recursive",
                         "--out", str(out2), "--conc", "16", "--prefetch", "2", "--passes", "1",
                         "--warmup-files", "0", "--no-floor",
                         "--novabf-config", str(_nb_codec_cfg(tmp_path, other))]) == 0
    (f,) = json.load(open(out2 / "summary.json"))["novabf"]["failed"]
    assert "not the tuned" in f["error"]


@pytest.mark.slow
@pytest.mark.parametrize("modality", ["sparse", "multivector"])
def test_a_codec_config_with_its_native_column_read_off_is_an_error_row(tmp_path, modality):
    """sparse goes through rust_fetch_sparse and multivector through rust_fetch_columns, not
    rust_fetch_dense: with the modality's switch off (the dense one left on) the setting is an
    error row, never compared"""
    pytest.importorskip("nova_bf.compute")
    data, _ = _codec_corpus(tmp_path, modality)
    cfg = _nb_codec_cfg(tmp_path, modality)
    key = io_tune.NOVABF_NATIVE_KEY[modality]
    cfg.write_text(cfg.read_text().replace(
        "rust_fetch_columns: true",
        f"rust_fetch_columns: true\n  rust_fetch_{key}: false\n  rust_fetch_dense: true"))
    out = tmp_path / "out"
    assert io_tune.main([str(data), "--column", "vec", "--modality", modality, "--recursive",
                         "--out", str(out), "--conc", "16", "--prefetch", "2", "--passes", "1",
                         "--warmup-files", "0", "--no-floor", "--novabf-config", str(cfg)]) == 0
    s = json.load(open(out / "summary.json"))
    (f,) = s["novabf"]["failed"]
    assert s["novabf"]["table"] == [] and f"rust_fetch {key} False" in f["error"]


@pytest.mark.slow
def test_a_nova_bf_config_sets_the_modality_and_its_column(tmp_path):
    pytest.importorskip("nova_bf.config")
    data, _ = _codec_corpus(tmp_path, "sparse")
    cfg = tmp_path / "nb.yaml"
    cfg.write_text(f"""
corpus: {{path: {data}, sparse_column: vec}}
queries: {{path: {tmp_path}/q.parquet, sparse_column: vec}}
output: {{path: {tmp_path}/o}}
params: {{io_workers: 2, rust_fetch_concurrency: 16, rust_fetch_part_mib: 16}}
searches: [{{vector_type: sparse, metric: dot, k: 5}}]
""")
    nb = io_tune.from_nova_bf_config(str(cfg))
    assert (nb["modality"], nb["column"]) == ("sparse", "vec")
    out = tmp_path / "out"
    assert io_tune.main(["--config", str(cfg), "--out", str(out), "--prefetch", "2", "--conc",
                         "16", "--passes", "1", "--warmup-files", "0", "--no-floor",
                         "--novabf-points", "none"]) == 0
    s = json.load(open(out / "summary.json"))
    assert (s["modality"], s["column"]) == ("sparse", "vec") and s["sweep"]
    # the header names the switch the sparse read goes through
    txt = open(out / "summary.txt").read()
    assert "(rust_fetch_sparse True)" in txt and "rust_fetch_dense" not in txt

#!/usr/bin/env python3
"""io_tune: benchmark corpus I/O independently of GPU search.

Run on the benchmark node before timed experiments (`bench tune` runs this
automatically):

    python -m bench.data.io_tune s3://bucket/corpus/ --column embedding --recursive \\
        --max-files 200 --out tune/
    python -m bench.data.io_tune --config my-nova-bf.yaml --max-files 200 --out tune/

`--config` loads corpus paths, include/exclude patterns, column names, and
I/O settings from a nova-bf config. Configured I/O settings are included
in the sweep, and CLI flags override them. Side-column sizes are obtained
from Parquet footers. A config whose searches are all sparse (or all
multivector) sets the modality and its column.

`--modality` (dense, sparse, multivector) picks the read path the harness
legs of that modality use; see `CODECS` for where each one's timed read
ends.

Measurements (settings run in seeded random order):

1. Network ceiling:
   Download whole objects using concurrent ranged GETs and reusable buffers,
   without decoding. Memory usage is approximately 2 * GETs * part size,
   independent of object size. The highest median throughput defines the
   ceiling. Skip with `--no-floor`.

2. Harness reader sweep:
   Measure the actual `ParquetSource` pipeline, including native downloads,
   decoding, and shared-memory buffering. Sweep prefetch, workers, GET
   concurrency, part size, and explicit `--point` settings. Each setting
   receives a warm-up followed by `--passes` timed passes. Failed settings
   and those exceeding available RAM are recorded as errors.

3. nova-bf comparison:
   Measure `nova_bf.compute.read_corpus` in a separate process using its
   actual reader configuration. Test the recommended setting by default,
   or every setting with `--novabf-points all`.
   At each compared setting the harness runs again (warm-up and timed
   passes), its readers and ring are released, and only then does nova-bf
   start, warm up on the same files and run its timed passes: the two never
   hold memory at the same time. Compare nova-bf against these paired harness
   measurements, not the original sweep measurements.

4. Recommendation:
   Select the least resource-intensive setting (files in flight, GETs,
   readers, then part size) meeting the throughput target:

   - With a GPU rate: GPU rate * (1 + headroom).
   - Otherwise: (1 - within) * min(network ceiling, best pipeline median).

   Settings within their measured pass spread of the target are reported
   as close calls.

Outputs (`--out`):
    floor.csv       Network ceiling measurements.
    sweep.csv       Per-pass measurements (harness, harness_paired, novabf).
    summary.json    Measurements and recommendation.
    summary.txt     Human-readable summary.
    novabf_*.log    nova-bf reader logs.

Equivalent I/O settings (R readers, W slots per reader, C GETs, M MiB):

    Harness:
        --workers R --prefetch W*R --range-concurrency C
        --range-scope total --range-mib M --read-mode native

    Experiment:
        io: {files_in_flight: R, window_per_reader: W, gets: C, part_mib: M}

    nova-bf:
        io_workers: R
        rust_fetch_concurrency: C
        rust_fetch_part_mib: M
        rust_fetch_dense: true      (dense)
        rust_fetch_sparse: true     (sparse)
        rust_fetch_columns: true    (multivector)

Harness prefetch must be divisible by the reader count to represent it
in an experiment config. nova-bf always uses a window of 2 * io_workers,
independent of harness prefetch.

The harness uses reader processes while nova-bf uses reader threads.
Confirm recommended settings with actual search runs. GPU computation,
host-to-device transfers, and result merging are not measured.
"""

from __future__ import annotations

import argparse
import csv
import glob
import itertools
import json
import os
import queue
import random
import re
import statistics
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

if not __package__:  # run as a plain script: put the repo root on sys.path so `bench` imports
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from bench.data import sources
from bench.data.formats import multivector as multivec
from bench.data.formats import sparse
from bench.data.sources import ParquetSource, list_parquet, native_import, native_url, read_footer

# Measure each modality's actual harness read path, from download through
# decoding into the shared-memory ring. The consumer discards each file.
#   dense: rust_fetch decodes directly into an (n, d) array.
#   sparse: rust_fetch decodes directly into SparseCodec's packed CSR block.
#   multivector: rust_fetch downloads, PyArrow decodes, and MultiVectorCodec
#     packs ragged document vectors.
# Query-vocabulary projection is excluded from both harness and nova-bf timings.
CODECS = {"dense": None, "sparse": sparse.CODEC, "multivector": multivec.CODEC}
# the nova-bf rust_fetch switch each modality's read goes through (its resolved value must be on)
NOVABF_NATIVE_KEY = {"dense": "dense", "sparse": "sparse", "multivector": "columns"}

LINE_RATE_GBPS = {"g5.8xlarge": 3.125, "g5.16xlarge": 3.125, "g5.12xlarge": 5.0,
                  "g5.24xlarge": 6.25, "g5.48xlarge": 12.5, "g5.xlarge": 1.25,
                  "g5.2xlarge": 1.25, "g5.4xlarge": 3.125}  # "up to"/sustained NIC GB/s
DEFAULT_NODE = "g5.8xlarge"   # the paper node: its line rate when this host's is unknown


# ---------------------------------------------------------------- helpers
def default_iface():
    """Name of the NIC that carries the default route, or None."""
    try:
        for line in open("/proc/net/route").read().splitlines()[1:]:
            f = line.split()
            if f[1] == "00000000":
                return f[0]
    except OSError:
        pass
    return None


def nic_rx(iface):
    """Bytes received so far on `iface` (0 when unknown)."""
    if not iface:
        return 0
    try:
        for line in open("/proc/net/dev").read().splitlines()[2:]:
            name, rest = line.split(":", 1)
            if name.strip() == iface:
                return int(rest.split()[0])
    except OSError:
        pass
    return 0


def mem_used_gb():
    """(used, total) system memory in GB, used = MemTotal - MemAvailable.

    Counts every process, the shared-memory ring and unreclaimable page cache.
    Returns (None, None) when /proc/meminfo cannot be read."""
    try:
        m = {}
        for line in open("/proc/meminfo"):
            k, v = line.split(":", 1)
            m[k] = int(v.split()[0])
        return (m["MemTotal"] - m["MemAvailable"]) / 2**20, m["MemTotal"] / 2**20
    except (OSError, KeyError, ValueError):
        return None, None


class MemPeak:
    """Peak of mem_used_gb() while the block runs (sampled every `dt` s)."""

    def __init__(self, dt=0.1):
        self.dt, self.peak, self._stop = dt, None, threading.Event()

    def _run(self):
        while not self._stop.is_set():
            u, _ = mem_used_gb()
            if u is not None:
                self.peak = u if self.peak is None else max(self.peak, u)
            self._stop.wait(self.dt)

    def __enter__(self):
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._t.join()


def instance_type():
    """EC2 instance type via IMDSv2, or None off EC2 (0.5 s timeout)."""
    import urllib.request
    try:
        tok = urllib.request.urlopen(urllib.request.Request(
            "http://169.254.169.254/latest/api/token", method="PUT",
            headers={"X-aws-ec2-metadata-token-ttl-seconds": "60"}), timeout=0.5).read().decode()
        return urllib.request.urlopen(urllib.request.Request(
            "http://169.254.169.254/latest/meta-data/instance-type",
            headers={"X-aws-ec2-metadata-token": tok}), timeout=0.5).read().decode()
    except Exception:
        return None


def gpu_rate_from(path):
    """GB/s of column bytes the GPU consumed in a finished run.

    Harness CSV: median of bytes / (engine_call_s + merge_s) over timed (warmup=0) rows.
    nova-bf log: gb / gpu_s of the last bf-bench line."""
    txt = open(path, errors="replace").read()
    if path.endswith(".csv"):
        rates = []
        for r in csv.DictReader(open(path)):
            if str(r.get("warmup")) not in ("0", "False", "false"):
                continue
            try:
                b, e = float(r["bytes"]), float(r["engine_call_s"]) + float(r.get("merge_s") or 0)
            except (KeyError, TypeError, ValueError):
                continue
            if e > 0:
                rates.append(b / e / 1e9)
        if not rates:
            raise SystemExit(f"--gpu-rate-from {path}: no timed rows with bytes / engine_call_s")
        return statistics.median(rates)
    ms = list(re.finditer(r"bf-bench .*?gb=([\d.]+) .*?gpu_s=([\d.]+)", txt))
    if not ms:
        raise SystemExit(f"--gpu-rate-from {path}: not a harness CSV and no bf-bench line")
    gb, gpu = map(float, ms[-1].groups())
    return gb / gpu


def from_nova_bf_config(path):
    """What io_tune needs from a nova-bf YAML.

    Uses nova-bf's own loader so ${VAR} expansion and validation match a real run."""
    from nova_bf.config import load_config  # needs nova-bf importable
    cfg = load_config(path)
    c, p = cfg.corpus, cfg.params
    side = set()
    if c.id_column:
        side.add(c.id_column)
    for spec in cfg.searches:
        f = spec.filter
        if f is not None:
            for cond in (*f.must, *f.should, *f.must_not):
                side.add(cond.field)
    kinds = sorted({spec.vector_type for spec in cfg.searches})
    modality = kinds[0] if len(kinds) == 1 else "dense"
    column = {"dense": c.dense_column, "sparse": c.sparse_column,
              "multivector": c.multivector_column}[modality]
    return {"corpus": c.path, "column": column, "modality": modality, "include": c.include,
            "exclude": c.exclude, "side_columns": sorted(side), "vector_types": kinds,
            "io_workers": p.io_workers, "conc": p.rust_fetch_concurrency,
            "part_mib": p.rust_fetch_part_mib, "rust_fetch_dense": p.rust_fetch_dense,
            "rust_fetch_sparse": p.rust_fetch_sparse, "rust_fetch_columns": p.rust_fetch_columns}


def filter_files(files, include, exclude):
    """Same rule as nova-bf's ``filter_corpus_files``: re.search on the full path,
    include first, then exclude."""
    if include:
        rx = re.compile(include)
        files = [f for f in files if rx.search(f.path)]
    if exclude:
        rx = re.compile(exclude)
        files = [f for f in files if not rx.search(f.path)]
    return files


def side_column_bytes(fs, files, columns, threads=32):
    """Compressed bytes of ``columns`` across ``files`` (footers only)."""
    import pyarrow.parquet as pq

    def one(ref):
        with fs.open_input_file(ref.path) as fh:
            md = pq.ParquetFile(fh).metadata
        out = dict.fromkeys(columns, 0)
        for rg in range(md.num_row_groups):
            g = md.row_group(rg)
            for j in range(g.num_columns):
                top = g.column(j).path_in_schema.split(".")[0]
                if top in out:
                    out[top] += g.column(j).total_compressed_size
        return out
    tot = dict.fromkeys(columns, 0)
    with ThreadPoolExecutor(threads) as ex:
        for d in ex.map(one, files):
            for k, v in d.items():
                tot[k] += v
    return tot


# ---------------------------------------------------------------- 1. floor
def mem_available_bytes():
    """MemAvailable in bytes, or None when /proc/meminfo cannot be read."""
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) << 10
    except (OSError, ValueError, IndexError):
        pass
    return None


BUFFERS_PER_THREAD = 2   # reads in flight per object: one completes while the next streams


def floor_buffer_bytes(nf, conc, part_bytes, biggest):
    """Bytes of each of the buffers a download thread reuses: room for its share of the GETs in
    flight (conc / nf parts, at least one), never more than the largest object. With
    BUFFERS_PER_THREAD of them per thread the floor holds about that many x conc x part size at
    most, whatever the object sizes."""
    share = max(1, -(-conc // max(1, nf)))
    return max(1, min(biggest, share * part_bytes))


def floor_one(files, url, client, nf, conc, part_mib, passes, iface, mem_margin=0.15):
    """One floor setting: `nf` objects downloaded at once, each read front to back in ranges,
    two ranges in flight per object (the next one is already streaming while the current one
    completes, so an object never waits on a gap between ranges), into the thread's own reused
    buffers; bytes discarded. Returns one row per pass."""
    nf = max(1, min(nf, len(files)))
    buf_len = floor_buffer_bytes(nf, conc, part_mib << 20, max(r.size for r in files))
    nbuf = nf * BUFFERS_PER_THREAD
    avail = mem_available_bytes()
    if avail is not None and nbuf * buf_len > (1 - mem_margin) * avail:
        raise MemoryError(f"floor buffers {nbuf} x {buf_len / 2**20:.0f} MiB > "
                          f"{1 - mem_margin:.0%} of MemAvailable ({avail / 2**30:.1f} GiB)")
    bufs = [np.ones(buf_len, dtype=np.uint8) for _ in range(nbuf)]  # pre-faulted
    free, lock = list(range(nf)), threading.Lock()

    def fetch(ref, ranges):
        with lock:
            slot = free.pop()
        try:
            u = url[ref.path]
            # one HEAD per object, and every range pinned to that version, as one whole-object
            # read would be
            etag = client.head(u)[1]

            def one(off, n, b):
                got = client.read_ranges_into(u, bufs[b], [(off, n, 0)], if_match=etag)
                if got != n:
                    raise IOError(f"{ref.path}: got {got} of {n} bytes at {off}")

            pending = []
            for k, off in enumerate(range(0, ref.size, buf_len)):
                if len(pending) == BUFFERS_PER_THREAD:   # the oldest buffer must be free again
                    pending.pop(0).result()
                b = slot * BUFFERS_PER_THREAD + k % BUFFERS_PER_THREAD
                pending.append(ranges.submit(one, off, min(buf_len, ref.size - off), b))
            for f in pending:
                f.result()
        finally:
            with lock:
                free.append(slot)

    def run(batch):
        with ThreadPoolExecutor(nbuf) as ranges, ThreadPoolExecutor(nf) as ex:
            list(ex.map(lambda r: fetch(r, ranges), batch))

    rows = []
    try:
        run(files[:nf])  # untimed warm-up: connections, TLS
        total = sum(r.size for r in files)
        for p in range(passes):
            rx0, t0 = nic_rx(iface), time.perf_counter()
            run(files)
            wall = time.perf_counter() - t0
            rows.append({"files_in_flight": nf, "conc": conc, "part_mib": part_mib, "pass": p,
                         "wall_s": wall, "bytes": total, "GBps": total / wall / 1e9,
                         "buffer_MiB": buf_len / 2**20, "buffers": nbuf,
                         "nic_rx_GBps": (nic_rx(iface) - rx0) / wall / 1e9})
            print(f"  floor  files {nf:>3}  pass {p}: {rows[-1]['GBps']:6.3f} GB/s "
                  f"(nic {rows[-1]['nic_rx_GBps']:.3f})", flush=True)
    finally:
        del bufs
    return rows


def floor(files, fs, in_flight, conc, part_mib, passes, iface, region, mem_margin=0.15):
    """The network ceiling per files in flight, in the order given, through one rust_fetch
    client. A setting that fails (the client or the URLs included) becomes an error row; the
    others still run, and io_tune never stops on the floor."""
    rows, setup = [], None
    for nf in in_flight:
        try:
            if setup is None:
                url = {r.path: native_url(fs, r.path)[0] for r in files}
                # same per-process client the reader pipeline uses
                setup = url, sources.native_client(
                    region or native_url(fs, files[0].path)[1], conc, part_mib << 20)
            rows += floor_one(files, setup[0], setup[1], nf, conc, part_mib, passes, iface,
                              mem_margin)
        except Exception as e:  # one bad setting (e.g. out of memory) must not end the tune
            print(f"  floor  files {nf}: FAILED {type(e).__name__}: {e}", flush=True)
            rows.append({"files_in_flight": nf, "conc": conc, "part_mib": part_mib,
                         "error": f"{type(e).__name__}: {e}"})
    return rows


# ---------------------------------------------------------------- 2. sweep
def drain(source, files, n_files=None, first=None):
    """One pass through the reader pipeline; the consumer holds nothing. `first` (a list), when
    given, gets the seconds to the first block appended."""
    rows = 0
    t0 = time.perf_counter()
    it = source.stream(n_files) if n_files else iter(source)
    try:
        for b in it:
            if first is not None and not first:
                first.append(time.perf_counter() - t0)
            rows += source._rows(b.vectors)   # a packed sparse / multivector block counts its rows
            del b  # releases the ring slot
    finally:
        close = getattr(it, "close", None)
        if close:
            close()
    return rows


def ring_bytes(src, n_files):
    """Bytes of the source's shared-memory ring: one slot per file in flight (at most the file
    count), one for the block the consumer holds, plus the overlap slots."""
    return (min(src.window, n_files) + 1 + src.extra_slots) * src.max_block_bytes()


def reader_transient_bytes(src, footers):
    """Estimate reader memory usage outside the shared-memory ring.

    Dense: staging buffers for downloads, pending and active decodes, and
    decoder scratch space, based on the largest file and per-reader decode limits.

    Sparse and multivector: compressed column data plus one decoded block.
    For native sparse reads, the block allowance covers retained staging buffers.
    """
    if src.codec is None:
        if src.reader == "process":
            procs, cpu = src.readers, max(src.reader_pa_threads[0])
            decode = sources.reader_decode_settings(cpu, src.downloads)
        else:
            procs, decode = 1, None
        return procs * max(sources.native_dense_read_transient(f, decode)
                           for f in footers.values())
    biggest = max(f.column_bytes for f in footers.values())
    return src.downloads * (biggest + src.max_block_bytes())


def release(src):
    """Close `src` and return what it still holds afterwards: live reader processes and
    shared-memory ring segments (empty when everything is released)."""
    procs = [e[0] for e in (src._procs.procs if src._procs is not None else ()) if e is not None]
    prefix = src.shm_prefix
    src.close()
    left = [f"reader pid {p.pid}" for p in procs if p.is_alive()]
    if prefix:
        left += sorted(glob.glob(sources._shm_path(glob.escape(prefix) + "*")))
    return left


def sweep_one(cfg, args, fs, files, footers, iface, system="harness"):
    """Time one I/O setting: warm up, then `args.passes` passes. A failure becomes an error row.
    The rows are tagged `system`. The source is released on return; a reader or ring segment
    that outlives it becomes an error row marked `unreleased`."""
    # as a GPU leg builds it: the stored dtype (the GPU legs widen on the device), the
    # experiment's GET scope, and the ring slots its overlapped copies hold
    src = ParquetSource(args.corpus, args.column, cfg["prefetch"], cfg["workers"], None,
                        fs=fs, files=files, read_mode="native",
                        range_concurrency=cfg["conc"], range_scope=args.range_scope,
                        range_bytes=cfg["part_mib"] << 20,
                        pa_cpu_threads=args.cpu_thread_count, pa_io_threads=args.io_thread_count,
                        reader_pool=args.reader_pool, extra_slots=args.extra_slots,
                        codec=CODECS[args.modality])
    src.footers.update(footers)
    out = []
    base_gb, _ = mem_used_gb()
    mp = MemPeak().__enter__()
    try:
        ring = ring_bytes(src, len(files))
        ring_gb = ring / 1e9
        # the ring lives in /dev/shm and is pre-faulted, so it takes RAM, not only tmpfs room:
        # a setting whose ring (plus what the readers hold while decoding) would not fit is an
        # error row, never an out-of-memory kill. Only the harness is counted: a paired nova-bf
        # pass (compare_one) starts after this source's memory is released
        need = ring + reader_transient_bytes(src, footers)
        avail = mem_available_bytes()
        if avail is not None and need > (1 - args.mem_margin) * avail:
            raise MemoryError(f"ring {ring / 2**30:.1f} GiB + readers "
                              f"{(need - ring) / 2**30:.1f} GiB > {1 - args.mem_margin:.0%} of "
                              f"MemAvailable ({avail / 2**30:.1f} GiB)")
        t0 = time.perf_counter()
        src.start()  # spawn readers, ring (untimed)
        start_s = time.perf_counter() - t0
        if args.warmup_files:
            drain(src, files, min(args.warmup_files, len(files)))  # untimed
        for p in range(args.passes):
            started = time.time()
            rx0, c0, t0 = nic_rx(iface), os.times(), time.perf_counter()
            first = []
            rows = drain(src, files, None, first)
            wall = time.perf_counter() - t0
            c1, rx = os.times(), nic_rx(iface) - rx0
            st = src.stats
            col_bytes = st.get("bytes") or sum(footers[r.path].column_bytes for r in files)
            wcpu = st.get("worker_cpu_user") + st.get("worker_cpu_sys")
            out.append({**cfg, "system": system, "started": started, "readers": src.readers, "per_reader_conc": src.range_concurrency,
                        "pass": p, "wall_s": wall, "rows": rows, "column_bytes": col_bytes,
                        "GBps": col_bytes / wall / 1e9, "nic_rx_GBps": rx / wall / 1e9,
                        "files_per_s": len(files) / wall,
                        "reader_cores": wcpu / wall if wcpu else None,
                        "parent_cores": ((c1.user - c0.user) + (c1.system - c0.system)) / wall,
                        "fallbacks": int(st.get("native_fallbacks")),
                        "ring_GB": ring_gb, "start_s": start_s,
                        "first_block_s": first[0] if first else None,
                        "mem_base_GB": base_gb, "mem_peak_GB": mp.peak})
            print(f"  prefetch {cfg['prefetch']:>3} workers {src.readers:>3} conc {cfg['conc']:>5} "
                  f"part {cfg['part_mib']:>3} MiB  pass {p}: {out[-1]['GBps']:6.3f} GB/s  "
                  f"{out[-1]['files_per_s']:6.1f} files/s  reader cores "
                  f"{out[-1]['reader_cores'] or 0:4.1f}  mem peak {mp.peak or 0:5.1f} GB",
                  flush=True)
    except Exception as e:  # one bad setting (e.g. out of memory) must not end the sweep
        print(f"  prefetch {cfg['prefetch']} workers {cfg['workers']} conc {cfg['conc']} "
              f"part {cfg['part_mib']}: FAILED {type(e).__name__}: {e}", flush=True)
        out.append({**cfg, "system": system, "error": f"{type(e).__name__}: {e}"})
    finally:
        mp.__exit__(None, None, None)
        left = release(src)
    if left:
        out.append({**cfg, "system": system, "unreleased": True,
                    "error": f"RuntimeError: still held after close: {', '.join(left)}"})
    return out


# ---------------------------------------------------------------- 2b. nova-bf's own reader
NOVABF_TAG = "NOVABF_READ "       # bench/data/novabf_read.py's record lines
# the nova-bf config variables a leg fills from its io: (bench/leg.py NOVABF_CONFIG_ENV), and
# the setting key each takes
NOVABF_IO_VARS = {"NOVABF_IO_WORKERS": "readers", "NOVABF_RUST_FETCH_CONC": "conc",
                  "NOVABF_RUST_FETCH_PART_MIB": "part_mib"}
BENCH_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def novabf_point(t):
    """nova-bf's knobs for a setting, as a leg at that experiment io point gets them:
    io_workers = files_in_flight (the setting's readers), its GETs and part size."""
    return {"readers": experiment_knobs(t)["files_in_flight"], "conc": t["conc"],
            "part_mib": t["part_mib"]}


def novabf_env(cfg_text, pt, corpus, column, base=None):
    """The environment nova-bf reads with at setting `pt`, as a leg sets it: each io variable
    the config references is set from the setting (one it does not reference is left alone, so
    the config's own value stays). NOVABF_CORPUS / NOVABF_VCOL default to the tuned corpus and
    column when referenced and not already set (`bench tune` sets them from the experiment)."""
    env = dict(os.environ if base is None else base)
    for var, k in NOVABF_IO_VARS.items():
        if "${" + var in cfg_text:
            env[var] = str(pt[k])
    for var, v in (("NOVABF_CORPUS", corpus), ("NOVABF_VCOL", column)):
        if "${" + var in cfg_text:
            env.setdefault(var, v)
    return env


# deadlines for the nova-bf child, so a hung read never stops the tune: its start (config load,
# warm-up), each timed pass (a multiple of the harness pass it follows, with a floor) and close
NB_START_TIMEOUT_S = 900
NB_PASS_TIMEOUT_MIN_S = 600
NB_PASS_TIMEOUT_X = 10
NB_CLOSE_TIMEOUT_S = 60
NOVABF_READ_CMD = [sys.executable, "-m", "bench.data.novabf_read"]


class NovabfChild:
    """nova-bf's own read path at setting `pt` in a child process (bench/data/novabf_read.py
    --stepped: nova_bf.compute.read_corpus over the same files in the same order), warmed up on
    start, then one timed pass per `one_pass` call. A failure (nova-bf resolving other knobs than
    the setting's, or missing a deadline, which kills it) becomes an error row from `close`; the
    harness passes it is paired with go on."""

    def __init__(self, cfg, a, files, footers, iface, popen=None):
        self.pt = novabf_point(cfg)
        self.base = {**cfg, "system": "novabf", "io_workers": self.pt["readers"],
                     "novabf_window": 2 * self.pt["readers"]}
        self.iface, self.n_files = iface, len(files)
        self.col_bytes = sum(footers[r.path].column_bytes for r in files)
        self.rows, self.error, self.end, self.proc = [], None, {}, None
        self.tag = (f"nova-bf io_workers {self.pt['readers']:>3} conc {self.pt['conc']:>5} "
                    f"part {self.pt['part_mib']:>3} MiB")
        # the file list names the corpus in full: removed in close()
        self.lst = os.path.join(a.out, f"novabf_files.{os.getpid()}.json")
        with open(self.lst, "w") as f:
            json.dump([r.path for r in files], f)
        self.log = open(os.path.join(a.out, "novabf_{}_{}_{}_{}.log".format(
            cfg["prefetch"], cfg["workers"], cfg["conc"], cfg["part_mib"])), "w")
        self.records = queue.Queue()
        try:
            env = novabf_env(open(a.novabf_config).read(), self.pt, a.corpus, a.column)
            # `popen`: how the child starts (bench/data/contain.py starts it memory-capped)
            self.proc = (popen or subprocess.Popen)(
                [*NOVABF_READ_CMD, os.path.abspath(a.novabf_config),
                 "--files-from", self.lst, "--stepped",
                 "--warmup-files", str(min(a.warmup_files, len(files)))],
                cwd=BENCH_ROOT, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, text=True, bufsize=1)
            self.pump = threading.Thread(target=self._pump, daemon=True)
            self.pump.start()
            self.got = self._read("settings", NB_START_TIMEOUT_S)
            # what nova-bf RESOLVED (environment over config), not the config's values
            rf = self.got.get("rust_fetch") or {}
            have = {"readers": self.got.get("io_workers_resolved"), "conc": rf.get("concurrency"),
                    "part_mib": rf.get("part_mib")}
            key = NOVABF_NATIVE_KEY[a.modality]
            if self.got.get("column") != a.column:
                raise ValueError(f"nova-bf reads column {self.got.get('column')!r} "
                                 f"(vector types {self.got.get('vector_types')}), not the tuned "
                                 f"{a.modality} column {a.column!r}: its config ({a.novabf_config}) "
                                 "searches another column or modality")
            if have != self.pt or rf.get(key) is not True:
                raise ValueError(
                    f"nova-bf resolved {have} (rust_fetch {key} {rf.get(key)}), not the "
                    f"setting {self.pt} with the native {key} read: its config "
                    f"({a.novabf_config}) does not take "
                    + "/".join("${%s}" % v for v in NOVABF_IO_VARS)
                    + ", or a NOVA_BF_RUST_FETCH_* variable overrides it")
        except Exception as e:
            self._fail(e)

    def _pump(self):
        """The child's output: records to the queue, the rest to the log; None at its end."""
        for line in self.proc.stdout:
            if line.startswith(NOVABF_TAG):
                self.records.put(json.loads(line[len(NOVABF_TAG):]))
            else:
                self.log.write(line)
        self.records.put(None)

    def _fail(self, e):
        """Record the failure and stop the child: nothing after a failure is compared."""
        self.error = f"{type(e).__name__}: {e}"
        print(f"  {self.tag}: FAILED {self.error}", flush=True)
        if self.proc is not None and self.proc.poll() is None:
            self.proc.kill()

    def _read(self, kind, timeout):
        """The child's next record of `kind` within `timeout` seconds."""
        deadline = time.monotonic() + timeout
        while True:
            try:
                rec = self.records.get(timeout=max(0.0, deadline - time.monotonic()))
            except queue.Empty:
                raise TimeoutError(f"no {kind} record from nova-bf within {timeout:.0f} s; "
                                   "killed") from None
            if rec is None:
                raise RuntimeError(f"novabf_read exit {self.proc.wait()} (see {self.log.name})")
            if rec["kind"] == kind:
                return rec

    def one_pass(self, p, harness_row=None):
        if self.error:
            return
        timeout = max(NB_PASS_TIMEOUT_MIN_S,
                      NB_PASS_TIMEOUT_X * ((harness_row or {}).get("wall_s") or 0))
        try:
            base_gb, _ = mem_used_gb()
            with MemPeak() as mp:
                started, rx0 = time.time(), nic_rx(self.iface)
                self.proc.stdin.write("pass\n")
                self.proc.stdin.flush()
                rec = self._read("pass", timeout)
                rx = nic_rx(self.iface)
            wall, rf = rec["wall_s"], self.got.get("rust_fetch") or {}
            self.rows.append({
                **self.base, "pass": p, "started": started, "wall_s": wall, "rows": rec["rows"],
                "column_bytes": self.col_bytes, "GBps": self.col_bytes / wall / 1e9,
                "nic_rx_GBps": (rx - rx0) / wall / 1e9, "files_per_s": rec["files"] / wall,
                "process_cores": rec["cpu_s"] / wall, "first_block_s": rec["first_block_s"],
                "fallbacks": rec["fallbacks"], "mem_base_GB": base_gb, "mem_peak_GB": mp.peak,
                "rust_fetch_dense": rf.get("dense"), "rust_fetch_sparse": rf.get("sparse"),
                "rust_fetch_columns": rf.get("columns"),
                "rust_fetch_threads": rf.get("threads"),
                "rust_fetch_chunks": rf.get("chunks"), "rust_fetch_staging_mib": rf.get("staging_mib"),
                "rust_fetch_decode_threads": rf.get("decode_threads"),
                "rust_fetch_backlog_mib": rf.get("backlog_mib"),
                # rust_fetch's decode counters over the pass (peaks: since its client was made)
                **{f"rust_fetch_{k}": v for k, v in (rec.get("decode_stats") or {}).items()},
                "pa_io_threads": self.got.get("io_thread_count"),
                "pa_cpu_threads": self.got.get("cpu_thread_count")})
            r = self.rows[-1]
            print(f"  {self.tag}  pass {p}: {r['GBps']:6.3f} GB/s  {r['files_per_s']:6.1f} "
                  f"files/s  process cores {r['process_cores']:4.1f}  mem peak "
                  f"{mp.peak or 0:5.1f} GB", flush=True)
        except Exception as e:
            self._fail(e)

    def close(self, passes):
        """The rows (or one error row); stops the child."""
        try:
            if self.proc is not None and self.proc.poll() is None:
                try:
                    self.proc.stdin.write("end\n")
                    self.proc.stdin.close()
                    if not self.error:
                        self.end = self._read("end", NB_CLOSE_TIMEOUT_S)
                    self.proc.wait(timeout=NB_CLOSE_TIMEOUT_S)
                except Exception as e:
                    if not self.error:
                        self._fail(e)
                    self.proc.kill()
            if self.proc is not None:
                self.proc.wait()
                self.pump.join(timeout=NB_CLOSE_TIMEOUT_S)
            if not self.error and len(self.rows) != passes:
                self._fail(RuntimeError(f"{len(self.rows)} of {passes} passes"))
        finally:
            self.log.close()
            os.remove(self.lst)
        if self.error:
            return [{**self.base, "error": self.error}]
        for r in self.rows:
            r.update({"maxrss_GB": self.end.get("maxrss_GB"),
                      "torch_imported": self.end.get("torch_imported")})
        return self.rows


def compare_one(cfg, a, fs, files, footers, iface):
    """Measure the harness and nova-bf sequentially at the same setting.

        Each runs its own warm-up and timed passes without sharing memory
        or I/O resources. If the harness fails to release its memory,
        record an error instead of running nova-bf.

        Returns (harness rows, nova-bf rows), tagging harness rows as
        `harness_paired`.
    """
    h = sweep_one(cfg, a, fs, files, footers, iface, system="harness_paired")
    if any(r.get("unreleased") for r in h):
        return h, [{**cfg, "system": "novabf",
                    "error": "RuntimeError: not started: the harness's memory was not released"}]
    by_pass = {r["pass"]: r for r in h if "error" not in r}
    nb = NovabfChild(cfg, a, files, footers, iface)
    try:
        for p in range(a.passes):
            nb.one_pass(p, by_pass.get(p))
    finally:
        n = nb.close(a.passes)
    return h, n


SETTING_KEYS = ["prefetch", "workers", "conc", "part_mib"]


def novabf_settings(mode, settings, rec):
    """The settings nova-bf is compared at: the recommended one (mode "recommended"), every
    setting of the sweep in its order ("all"), or none."""
    if mode == "all":
        return list(settings)
    return [{k: rec[k] for k in SETTING_KEYS}] if mode == "recommended" and rec else []


def novabf_table(nb_rows, paired_rows, ceiling, within):
    """One row per compared setting (failed ones left out): nova-bf's median beside the median
    of the harness passes run just before it, at exactly that setting. `below`: nova-bf is
    more than `within` under that harness median."""
    harness = {tuple(t[k] for k in SETTING_KEYS): t for t in summarise(paired_rows, SETTING_KEYS)}
    out = []
    for t in summarise(nb_rows, SETTING_KEYS):
        key = tuple(t[k] for k in SETTING_KEYS)
        rs = [r for r in nb_rows if "error" not in r and tuple(r[k] for k in SETTING_KEYS) == key]
        h = harness.get(key)
        out.append({**t, "io_workers": rs[0]["io_workers"], "novabf_window": rs[0]["novabf_window"],
                    "files_per_s": statistics.median(r["files_per_s"] for r in rs),
                    "process_cores": statistics.median(r["process_cores"] for r in rs),
                    "first_block_s": _median_or_none(r.get("first_block_s") for r in rs),
                    "mem_peak_GB": max((r.get("mem_peak_GB") or 0) for r in rs),
                    "maxrss_GB": max((r.get("maxrss_GB") or 0) for r in rs),
                    "fallbacks": sum(r.get("fallbacks") or 0 for r in rs),
                    "torch_imported": any(r.get("torch_imported") for r in rs),
                    "harness": h, "pct_of_harness": t["GBps"] / h["GBps"] if h else None,
                    "pct_of_ceiling": t["GBps"] / ceiling if ceiling else None,
                    "below": bool(h) and t["GBps"] < (1 - within) * h["GBps"]})
    return out


def novabf_lines(nbt, within):
    """The nova-bf report lines, one per compared setting."""
    out = []
    for t in nbt:
        h = t["harness"]
        hs = (f"{1000 * h['GBps']:.0f} MB/s [{1000 * h['GBps_min']:.0f}, "
              f"{1000 * h['GBps_max']:.0f}], {h['reader_cores']:.1f} reader cores, first file "
              f"{h['first_block_s'] or 0:.3f} s" if h else "no harness passes")
        out.append(f"  {t['prefetch']} ring slots / {t['workers']} readers, {t['conc']} GETs, "
                   f"{t['part_mib']} MiB: harness {hs}")
        out.append(f"    nova-bf io_workers {t['io_workers']} (window {t['novabf_window']} files): "
                   f"{1000 * t['GBps']:.0f} MB/s [{1000 * t['GBps_min']:.0f}, "
                   f"{1000 * t['GBps_max']:.0f}]"
                   + (f" = {t['pct_of_harness']:.0%} of the harness" if h else "")
                   + (f", {t['pct_of_ceiling']:.0%} of the ceiling" if t["pct_of_ceiling"] else "")
                   + f"; {t['files_per_s']:.1f} files/s; {t['process_cores']:.1f} cores"
                   + (f"; first file {t['first_block_s']:.3f} s" if t["first_block_s"] is not None
                      else "")
                   + f"; max RSS {t['maxrss_GB']:.1f} GB; fallbacks {t['fallbacks']}"
                   + ("  BELOW THE HARNESS" if t["below"] else ""))
    return out


def novabf_warnings(nbt, within):
    return [f"nova-bf's reader is {1 - t['pct_of_harness']:.0%} below the harness at "
            f"{t['prefetch']} ring slots / {t['workers']} readers / {t['conc']} GETs / "
            f"{t['part_mib']} MiB ({1000 * t['GBps']:.0f} vs {1000 * t['harness']['GBps']:.0f} "
            f"MB/s, harness then nova-bf, never together; more than --within {within:.0%}; read alone, an upper "
            "bound of its in-search read speed)"
            for t in nbt if t["below"]]


# ---------------------------------------------------------------- 3. report
def summarise(rows, keys):
    """One row per setting (grouped by `keys`): median, min and max GB/s over its passes,
    a setting with any error row left out."""
    failed = {tuple(r[k] for k in keys) for r in rows if "error" in r}
    groups = {}
    for r in rows:
        k = tuple(r[k] for k in keys)
        if k not in failed:   # a setting that failed part-way counts as failed, passes and all
            groups.setdefault(k, []).append(r)
    res = []
    for k, rs in groups.items():
        res.append({**dict(zip(keys, k)), "n": len(rs),
                    "GBps": statistics.median(r["GBps"] for r in rs),
                    "GBps_min": min(r["GBps"] for r in rs),
                    "GBps_max": max(r["GBps"] for r in rs),
                    "wall_s": statistics.median(r["wall_s"] for r in rs),
                    **({"readers": rs[0]["readers"], "ring_GB": rs[0]["ring_GB"],
                        "reader_cores": statistics.median(r["reader_cores"] or 0 for r in rs),
                        "files_per_s": statistics.median(r["files_per_s"] for r in rs),
                        "mem_peak_GB": max((r.get("mem_peak_GB") or 0) for r in rs),
                        "mem_base_GB": min((r.get("mem_base_GB") or 0) for r in rs),
                        "first_block_s": _median_or_none(r.get("first_block_s") for r in rs)}
                       if "ring_GB" in rs[0] else {})})
    return res


def _median_or_none(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


def ceiling_of(ftable):
    """The network ceiling: the best floor setting's median GB/s; None without a floor."""
    return max((t["GBps"] for t in ftable), default=None)


def experiment_knobs(t):
    """The experiment knobs that express a setting: its readers (min(prefetch, workers)) are
    io.files_in_flight and nova-bf's io_workers; its ring slots (prefetch) are
    io.window_per_reader x readers, so window_per_reader is None when the slots are not a whole
    multiple of the readers (no `io:` expresses that setting)."""
    slots = t["prefetch"]
    readers = min(slots, t.get("workers") or slots)
    return {"files_in_flight": readers, "slots": slots,
            "window_per_reader": slots // readers if slots % readers == 0 else None}


def knob_lines(t, range_scope, modality="dense"):
    """The recommendation in each system's own knobs (see the module docstring)."""
    k = experiment_knobs(t)
    r, s, w, c, m = k["files_in_flight"], k["slots"], k["window_per_reader"], t["conc"], t["part_mib"]
    exp = (f"  experiment io: files_in_flight: {r}, window_per_reader: {w}, gets: {c}, "
           f"part_mib: {m}" if w else
           f"  experiment io: NOT EXPRESSIBLE: {s} ring slots over {r} readers is not a whole "
           "number of slots per reader (io.window_per_reader)")
    return [exp,
            f"  harness: --read-mode native --prefetch {s} --workers {r} "
            f"--range-concurrency {c} --range-scope {range_scope} --range-mib {m}",
            f"  nova-bf params: io_workers: {r}, rust_fetch_{NOVABF_NATIVE_KEY[modality]}: true, "
            f"rust_fetch_concurrency: {c}, rust_fetch_part_mib: {m} (nova-bf's own window is "
            f"2 x io_workers = {2 * r} files, not the {s} ring slots measured here)"]


def cost(t):
    """How costly a setting is: files in flight, then GETs, reader processes, part size."""
    return (t["prefetch"], t["conc"], t["readers"], t["part_mib"])


def recommend(table, need, within, ceiling=None, mem_cap=None, passes=None):
    """The cheapest setting whose median reaches the bar; returns (setting, bar GB/s, basis).

    Only settings with all `passes` timed passes (when given) and whose measured peak memory
    stays under `mem_cap` GB count. With `need` (a
    GPU rate) the bar is `need` (basis "gpu"; nothing reaches it: the fastest, so the verdict
    can say NOT SUSTAINED). Otherwise bar = (1 - within) x min(ceiling, best median): within
    `within` of the best achieved, capped by the network ceiling when that reads lower (basis
    "ceiling", else "best"). A higher ceiling never lowers the bar, so it never makes the pick
    cheaper, and the pick never costs more than with no ceiling at all."""
    if passes:
        table = [t for t in table if t["n"] == passes]
    if mem_cap:
        table = [t for t in table if (t.get("mem_peak_GB") or 0) <= mem_cap]
    if not table:
        return None, None, None
    if need:
        ok = [t for t in table if t["GBps"] >= need]
        return (min(ok, key=cost) if ok else max(table, key=lambda t: t["GBps"])), need, "gpu"
    best = max(t["GBps"] for t in table)
    capped = ceiling is not None and ceiling < best
    bar = (1 - within) * (ceiling if capped else best)
    ok = [t for t in table if t["GBps"] >= bar]
    return min(ok, key=cost), bar, "ceiling" if capped else "best"


FLOOR_BELOW = ("floor read below the pipeline: ceiling likely under-measured; the pick is based "
               "on it")
FLOOR_NONE = "every floor setting failed: no network ceiling; the bar is the best median's"


def floor_warnings(no_floor, floor_rows, ceiling, table):
    """What to shout about the floor: every floor setting failed, or the ceiling it measured
    reads below the best pipeline median (impossible for a true ceiling)."""
    out = []
    if not no_floor and floor_rows and all("error" in r for r in floor_rows):
        out.append(FLOOR_NONE)
    if ceiling is not None and table and ceiling < max(t["GBps"] for t in table):
        out.append(f"{FLOOR_BELOW} ({1000 * ceiling:.0f} < {1000 * max(t['GBps'] for t in table):.0f} MB/s)")
    return out


def close_calls(table, bar):
    """The settings whose median is within their own pass-to-pass spread (max - min) of the
    bar: another run could put them on the other side of it."""
    return [t for t in table
            if abs(t["GBps"] - bar) <= t.get("GBps_max", t["GBps"]) - t.get("GBps_min", t["GBps"])]


def format_table(table, ceiling, n_files, mem_cap=None, bar=None):
    """The sweep table, fastest first: one line per setting (its ring slots, --prefetch, and
    reader processes) with its median, min and max MB/s
    over the passes, % of the network ceiling, files read per pass and median wall seconds."""
    close = {id(t) for t in close_calls(table, bar)} if bar is not None else set()
    out = [f"{'ring slots':>15} {'gets':>5} {'part_mib':>8} {'readers':>7} {'MB/s':>7} "
           f"{'min':>7} {'max':>7} {'% ceiling':>9} {'files':>5} {'wall s':>7} {'mem peak GB':>11}"]
    for t in sorted(table, key=lambda t: -t["GBps"]):
        pct = f"{100 * t['GBps'] / ceiling:.0f} %" if ceiling else "-"
        over = mem_cap and (t.get("mem_peak_GB") or 0) > mem_cap
        out.append(f"{t['prefetch']:>15} {t['conc']:>5} {t['part_mib']:>8} {t['readers']:>7} "
                   f"{1000 * t['GBps']:7.0f} {1000 * t['GBps_min']:7.0f} "
                   f"{1000 * t.get('GBps_max', t['GBps']):7.0f} {pct:>9} {n_files:>5} "
                   f"{t['wall_s']:7.2f} {t['mem_peak_GB'] or 0:11.1f}"
                   + ("  OVER MEMORY CAP" if over else "") + ("  close call" if id(t) in close else ""))
    return out


def pick_files(files, max_files, min_pass_s, line_gbps, min_count):
    """The files to tune on and why: the first `max_files` when given; else the shortest prefix
    whose bytes take `min_pass_s` seconds at the line rate, and at least `min_count` files (two
    waves of the largest files in flight); else all."""
    if max_files:
        return files[:max_files], f"max_files {max_files}"
    if min_pass_s:
        need, got, n = line_gbps * 1e9 * min_pass_s, 0, 0
        for r in files:
            if got >= need:
                break
            got += r.size
            n += 1
        n = min(len(files), max(n, min_count))
        return files[:n], (f"{n} files: a pass of at least {min_pass_s:g} s at {line_gbps:g} GB/s "
                           f"(object bytes), and at least {min_count} files")
    return files, "all files"


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("corpus", nargs="?", default=None,
                    help="parquet file or directory; local path or s3://bucket/prefix "
                         "(default: the --config's corpus.path)")
    ap.add_argument("--config", default=None,
                    help="a nova-bf YAML: corpus path, include/exclude, dense_column, side "
                         "columns and its I/O params (flags override it)")
    ap.add_argument("--column", default=None, help="the vector column (default: embedding)")
    ap.add_argument("--modality", choices=sorted(CODECS), default=None,
                    help="the read path timed: the harness legs' for this modality (default: "
                         "the --config's searches' if they are all one vector type, else dense)")
    ap.add_argument("--recursive", action="store_true",
                    help="list *.parquet recursively (always on with --config, as nova-bf)")
    ap.add_argument("--include", default=None, help="regex the full path must match")
    ap.add_argument("--exclude", default=None, help="regex that drops a path")
    ap.add_argument("--max-files", type=int, default=0,
                    help="tune on the first N files (path order); 0 = --min-pass-s decides, "
                         "else all")
    ap.add_argument("--min-pass-s", type=float, default=0,
                    help="with no --max-files: the fewest files whose bytes take this many "
                         "seconds at the line rate (and two waves of the largest files in "
                         "flight); 0 = all files")
    ap.add_argument("--line-gbps", type=float, default=None,
                    help="the NIC line rate for --min-pass-s (default: this instance type's, "
                         "else the paper node's)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--passes", type=int, default=3,
                    help="timed passes per setting, floor included (the median counts)")
    ap.add_argument("--seed", type=int, default=None,
                    help="seed of the random order the settings run in (default: a fresh one, "
                         "recorded)")
    ap.add_argument("--point", type=int, nargs="+", action="append", default=[],
                    metavar="N",
                    help="one more setting swept besides the grid (repeatable): FILES_IN_FLIGHT "
                         "GETS PART_MIB [WINDOW_PER_READER], an experiment io point (readers = "
                         "FILES_IN_FLIGHT, ring slots = WINDOW_PER_READER x that, default 1)")
    ap.add_argument("--warmup-files", type=int, default=4,
                    help="untimed files read by each setting first")
    ap.add_argument("--prefetch", type=int, nargs="+", default=[4, 8, 16, 32],
                    help="files in flight (== nova-bf io_workers)")
    ap.add_argument("--workers", type=int, nargs="+", default=[0],
                    help="reader processes cap; 0 = one per file in flight (readers = "
                         "min(prefetch, workers))")
    ap.add_argument("--conc", type=int, nargs="+", default=[512, 1024],
                    help="ranged GETs in flight in TOTAL (split across readers)")
    ap.add_argument("--part-mib", type=int, nargs="+", default=[16], help="GET size, MiB")
    ap.add_argument("--cpu-thread-count", type=int, default=0,
                    help="Arrow decode pool total (0 = default; native decode uses rust_fetch's own)")
    ap.add_argument("--io-thread-count", type=int, default=0)
    ap.add_argument("--reader-pool", choices=sources.READER_POOLS, default="split")
    ap.add_argument("--range-scope", choices=sources.RANGE_SCOPES, default="total",
                    help="total = --conc is shared by the reader processes (the legs' default); "
                         "per-file = each reader gets it")
    ap.add_argument("--extra-slots", type=int, default=0,
                    help="ring slots beyond files in flight + 1: one per overlapped GPU copy "
                         "direction the legs use (their ring is that much larger)")
    ap.add_argument("--no-floor", action="store_true", help="skip the network-ceiling step")
    ap.add_argument("--floor-files", type=int, nargs="+", default=None,
                    help="files in flight for the floor (default: the --prefetch values)")
    ap.add_argument("--region", default=None,
                    help="S3 region for the floor's client (default: pyarrow's resolved one)")
    gpu = ap.add_mutually_exclusive_group()
    gpu.add_argument("--gpu-rate", type=float, default=None,
                     help="GB/s of column bytes the GPU consumes (engine time only)")
    gpu.add_argument("--gpu-rate-from", default=None,
                     help="harness CSV or nova-bf log of a finished run to read that rate from")
    ap.add_argument("--headroom", type=float, default=0.15,
                    help="with a GPU rate: require I/O >= rate x (1 + headroom)")
    ap.add_argument("--within", type=float, default=0.03,
                    help="without one: cheapest setting within this fraction of the network "
                         "ceiling (else of the best setting seen)")
    ap.add_argument("--novabf-config", default=None,
                    help="the nova-bf config to time nova-bf's own reader with (default: "
                         "--config); its ${NOVABF_*} come from the environment, the io ones "
                         "from each setting")
    ap.add_argument("--novabf-points", choices=["recommended", "all", "none"],
                    default="recommended",
                    help="where nova-bf's own reader is timed: the recommended setting, every "
                         "setting of the sweep, or nowhere")
    ap.add_argument("--iface", default=None, help="NIC to count bytes on (default route's)")
    ap.add_argument("--mem-margin", type=float, default=0.15,
                    help="never recommend a setting whose measured peak memory leaves less "
                         "than this fraction of RAM free (the engine and queries need room too)")
    return ap


def main(argv=None):
    ap = build_parser()
    a = ap.parse_args(argv)
    for pt in a.point:
        if len(pt) not in (3, 4) or min(pt) < 1:
            ap.error(f"--point {' '.join(map(str, pt))}: FILES_IN_FLIGHT GETS PART_MIB "
                     "[WINDOW_PER_READER], positive integers")
    os.makedirs(a.out, exist_ok=True)
    iface = a.iface or default_iface()
    nb = from_nova_bf_config(a.config) if a.config else None
    a.novabf_config = a.novabf_config or a.config
    if nb:
        a.corpus = a.corpus or nb["corpus"]
        a.column = a.column or nb["column"]
        a.modality = a.modality or nb["modality"]
        a.include = a.include if a.include is not None else nb["include"]
        a.exclude = a.exclude if a.exclude is not None else nb["exclude"]
        a.recursive = True
        # the config's own setting is always one of the swept points
        a.prefetch = sorted(set(a.prefetch) | {nb["io_workers"]})
        a.conc = sorted(set(a.conc) | {nb["conc"]})
        a.part_mib = sorted(set(a.part_mib) | {nb["part_mib"]})
    if not a.corpus:
        ap.error("give a corpus or --config")
    a.column = a.column or "embedding"
    a.modality = a.modality or "dense"

    # the settings: the grid, plus the extra points; run in a seeded random order (floor too),
    # so a drift in the network over the tune does not always land on the same settings
    settings = []
    for p, wk, c, m in itertools.product(a.prefetch, a.workers, a.conc, a.part_mib):
        settings.append({"prefetch": p, "workers": wk or p, "conc": c, "part_mib": m})
    for p, c, m, *w in a.point:
        cfg = {"prefetch": p * (w[0] if w else 1), "workers": p, "conc": c, "part_mib": m}
        if cfg not in settings:
            settings.append(cfg)
    floor_files = sorted(set(a.floor_files or [t["prefetch"] for t in settings]))
    if a.seed is None:
        a.seed = random.SystemRandom().randrange(2**31)
    rng = random.Random(a.seed)
    rng.shuffle(settings)
    rng.shuffle(floor_files)

    native_import()
    fs, files = list_parquet(a.corpus, recursive=a.recursive)
    n_listed = len(files)
    files = filter_files(files, a.include, a.exclude)
    if not files:
        raise SystemExit(f"no files left after include={a.include!r} exclude={a.exclude!r}")
    itype = instance_type()
    line = LINE_RATE_GBPS.get(itype or "")
    line_rate = a.line_gbps or line or LINE_RATE_GBPS[DEFAULT_NODE]
    most = max([t["prefetch"] for t in settings] + floor_files)
    files, files_rule = pick_files(files, a.max_files, a.min_pass_s, line_rate, 2 * most)
    native_url(fs, files[0].path)  # local or plain s3:// only (refused otherwise)
    t0 = time.perf_counter()
    with ThreadPoolExecutor(32) as ex:  # one small read per file, in parallel
        footers = dict(zip((r.path for r in files),
                           ex.map(lambda r: read_footer(fs, r.path, a.column), files)))
    f0 = footers[files[0].path]
    total = sum(r.size for r in files)
    if a.modality != "dense" and CODECS[a.modality].block_bytes(f0, None) is None:
        raise SystemExit(f"--modality {a.modality}: {files[0].path}: column {a.column!r} is not "
                         f"a {a.modality} column ({f0.value_type})")
    shape = {"dense": f"d={f0.dim}", "sparse": f"<= {f0.sparse_nnz} nonzeros",
             "multivector": f"<= {f0.mv_values} token values"}[a.modality]
    head = (f"{a.modality} corpus {a.corpus}: {len(files)} files, {total / 1e9:.2f} GB, column "
            f"{a.column!r} {shape}, {f0.num_rows} rows / {f0.num_row_groups} row group(s) in "
            f"the first file; footers {time.perf_counter() - t0:.1f} s; host {itype or '?'} "
            f"({os.cpu_count()} CPUs{f', NIC {line} GB/s' if line else ''}; "
            f"OMP_NUM_THREADS {os.environ.get('OMP_NUM_THREADS', 'unset')})")
    head += (f"\n  selected {len(files)} of {n_listed} listed files (include={a.include!r} "
             f"exclude={a.exclude!r}; {files_rule})"
             f"\n  order: seed {a.seed}; floor files in flight {floor_files}; settings "
             + ", ".join(f"{t['prefetch']}/{t['conc']}/{t['part_mib']}" for t in settings))
    if nb:
        native = f"rust_fetch_{NOVABF_NATIVE_KEY[a.modality]}"  # the tuned modality's switch
        head += (f"\n  config {a.config}: searches {', '.join(nb['vector_types'])}; config I/O "
                 f"io_workers {nb['io_workers']}, rust_fetch {nb['conc']} GETs / "
                 f"{nb['part_mib']} MiB parts ({native} {nb[native]})")
        if len(nb["vector_types"]) > 1:
            head += (f"\n  NOTE: the config searches {'/'.join(nb['vector_types'])}; the sweep "
                     f"reads the {a.modality} column {a.column!r} only")
        if nb["side_columns"]:
            side = side_column_bytes(fs, files, nb["side_columns"])
            col = sum(footers[r.path].column_bytes for r in files)
            head += (f"\n  side columns nova-bf also fetches: "
                     + ", ".join(f"{k} {v / 1e9:.3f} GB" for k, v in side.items())
                     + f" = {sum(side.values()) / max(col, 1):.1%} of the vector column "
                     "(not read by the sweep)")
    print(head, flush=True)

    floor_rows = []
    if not a.no_floor:
        print("network ceiling (whole-object downloads, no decode):", flush=True)
        floor_rows = floor(files, fs, floor_files, max(t["conc"] for t in settings),
                           max(t["part_mib"] for t in settings), a.passes, iface, a.region,
                           a.mem_margin)
        with open(os.path.join(a.out, "floor.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=sorted({k for r in floor_rows for k in r}))
            w.writeheader()
            w.writerows(floor_rows)

    print("reader pipeline (fetch + decode into the ring, consumer does nothing):", flush=True)
    sweep_rows = []
    for cfg in settings:
        sweep_rows += sweep_one(cfg, a, fs, files, footers, iface)
        fields = sorted({k for r in sweep_rows for k in r})
        with open(os.path.join(a.out, "sweep.csv"), "w", newline="") as f:  # rewritten each step
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(sweep_rows)

    need_src = None
    gpu_rate = a.gpu_rate
    if a.gpu_rate_from:
        gpu_rate, need_src = gpu_rate_from(a.gpu_rate_from), a.gpu_rate_from
    need = gpu_rate * (1 + a.headroom) if gpu_rate else None
    table = summarise(sweep_rows, ["prefetch", "workers", "conc", "part_mib"])
    ftable = summarise(floor_rows, ["files_in_flight", "conc", "part_mib"])
    _, mem_total = mem_used_gb()
    mem_cap = mem_total * (1 - a.mem_margin) if mem_total else None
    ceiling = ceiling_of(ftable)
    rec, target, basis = recommend(table, need, a.within, ceiling, mem_cap, a.passes)
    close = close_calls(table, target) if rec and basis != "gpu" else []
    warnings = floor_warnings(a.no_floor, floor_rows, ceiling, table)

    nb_rows, paired_rows, nbt = [], [], []
    if a.novabf_config and a.novabf_points != "none":
        cmp = novabf_settings(a.novabf_points, settings, rec)
        if cmp:
            print("harness vs nova-bf's own reader (read_corpus, consumer does nothing), the "
                  "harness first, then nova-bf once the harness's memory is released:",
                  flush=True)
        for cfg in cmp:
            h, n = compare_one(cfg, a, fs, files, footers, iface)
            paired_rows += h
            nb_rows += n
        if nb_rows:
            rows = sweep_rows + paired_rows + nb_rows
            with open(os.path.join(a.out, "sweep.csv"), "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=sorted({k for r in rows for k in r}))
                w.writeheader()
                w.writerows(rows)
        nbt = novabf_table(nb_rows, paired_rows, ceiling, a.within)
        warnings += novabf_warnings(nbt, a.within)

    lines = [head, ""] + [f"WARNING: {w}" for w in warnings] + ([""] if warnings else [])
    if ftable:
        lines.append("network ceiling (whole objects, no decode; MB/s by files in flight, "
                     "median [min, max] over the passes):")
        lines += [f"  {t['files_in_flight']:>4} files: {1000 * t['GBps']:8.0f} "
                  f"[{1000 * t['GBps_min']:.0f}, {1000 * t['GBps_max']:.0f}]"
                  for t in sorted(ftable, key=lambda t: t["files_in_flight"])]
        lines.append(f"  ceiling = the best of these medians: {1000 * ceiling:.0f} MB/s")
        lines.append("")
    lines += format_table(table, ceiling, len(files), mem_cap,
                          target if rec and basis != "gpu" else None)
    if mem_total:
        lines.append(f"memory: {mem_total:.0f} GB total; cap for a recommendation "
                     f"{mem_cap:.0f} GB ({a.mem_margin:.0%} kept free); 'mem peak' = system-wide "
                     "MemTotal-MemAvailable during the setting (readers, ring, this process)")
    failed = [r for r in sweep_rows if "error" in r]
    if failed:
        lines.append(f"{len(failed)} setting(s) failed, see sweep.csv")
    ffailed = [r for r in floor_rows if "error" in r]
    if ffailed:
        lines.append(f"{len(ffailed)} floor setting(s) failed, see floor.csv")
    lines.append("")
    if rec:
        if basis == "gpu":
            lines.append(f"GPU consumes {gpu_rate:.3f} GB/s"
                         f"{f' (from {need_src})' if need_src else ''}; target with "
                         f"{a.headroom:.0%} headroom {need:.3f} GB/s")
            verdict = ("SUSTAINED" if rec["GBps"] >= need else
                       f"NOT SUSTAINED: best I/O {rec['GBps']:.3f} GB/s < {need:.3f}; the GPU will "
                       f"wait ~{max(0.0, 1 - rec['GBps'] / gpu_rate):.0%} of the time")
            lines.append(f"verdict: {verdict}")
        else:
            of = ("the network ceiling (it reads below the best setting)" if basis == "ceiling"
                  else "the best median" + ("" if ceiling else " (no network ceiling measured)"))
            lines.append(f"rule: the cheapest setting whose median is within {a.within:.0%} of "
                         f"{of}: bar {1000 * target:.0f} MB/s")
            if close:
                lines.append("close call (median within its own pass spread of the bar): "
                             + "; ".join(f"{t['prefetch']}/{t['conc']}/{t['part_mib']} "
                                         f"{1000 * t['GBps']:.0f} [{1000 * t['GBps_min']:.0f}, "
                                         f"{1000 * t['GBps_max']:.0f}]"
                                         for t in sorted(close, key=cost)))
        if ceiling:
            lines.append(f"recommended setting reaches {rec['GBps'] / ceiling:.0%} of the measured "
                         f"network ceiling ({1000 * ceiling:.0f} MB/s)"
                         + (f", {rec['GBps'] / line:.0%} of the NIC's {line} GB/s" if line else ""))
        lines += [
            f"RECOMMENDED: {rec['readers']} readers, {rec['prefetch']} ring slots, "
            f"{rec['conc']} GETs, {rec['part_mib']} MiB parts -> {1000 * rec['GBps']:.0f} MB/s "
            f"({rec['ring_GB']:.1f} GB ring, peak {rec['mem_peak_GB']:.1f} GB used)",
            *knob_lines(rec, a.range_scope, a.modality)]
    if nb and rec:
        base = next((t for t in table if (t["prefetch"], t["conc"], t["part_mib"]) ==
                     (nb["io_workers"], nb["conc"], nb["part_mib"])
                     and t["readers"] == min(nb["io_workers"], len(files))), None)
        if base:
            lines.append(f"  your config (io_workers {nb['io_workers']}, {nb['conc']} GETs, "
                         f"{nb['part_mib']} MiB): {base['GBps']:.3f} GB/s = "
                         f"{base['GBps'] / rec['GBps']:.0%} of the recommendation")
    if a.novabf_config and a.novabf_points != "none":
        lines += ["", "nova-bf's own reader (nova_bf.compute.read_corpus in its own process: "
                  "io_workers threads sharing one rust_fetch client, a window of 2 x io_workers "
                  "files, each file taken in order and dropped; no GPU) beside the harness at the "
                  "same setting, run after the harness's passes once its readers and ring are released "
                  "(never both at once); MB/s "
                  "median [min, max]. Read alone, with no GPU dispatch or exchange threads "
                  "competing, this is an upper bound of nova-bf's read speed inside a search, so "
                  "a BELOW THE HARNESS here is conservative:"]
        lines += novabf_lines(nbt, a.within) or ["  no setting measured"]
        nb_failed = [r for r in nb_rows if "error" in r]
        if nb_failed:
            lines.append(f"  {len(nb_failed)} nova-bf setting(s) failed: "
                         + "; ".join(r["error"] for r in nb_failed))
    elif not a.novabf_config:
        lines += ["", "nova-bf's own reader: not measured (no --novabf-config or --config)"]
    txt = "\n".join(lines)
    print("\n" + txt, flush=True)
    open(os.path.join(a.out, "summary.txt"), "w").write(txt + "\n")
    json.dump({"corpus": a.corpus, "modality": a.modality, "column": a.column,
               "nova_bf_config": nb, "files": len(files), "bytes": total, "instance": itype,
               "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
               "nic_GBps": line, "floor": ftable, "sweep": table, "gpu_rate_GBps": gpu_rate,
               "ceiling_GBps": ceiling, "target_GBps": target, "basis": basis,
               "within": a.within, "recommended": rec, "close_calls": close,
               "warnings": warnings,
               "novabf": {"config": a.novabf_config, "points": a.novabf_points, "table": nbt,
                          "failed": [r for r in nb_rows if "error" in r]},
               "seed": a.seed, "floor_order": floor_files,
               "sweep_order": [[t["prefetch"], t["conc"], t["part_mib"]] for t in settings],
               "files_rule": files_rule, "line_rate_GBps": line_rate, "passes": a.passes,
               "args": vars(a)},
              open(os.path.join(a.out, "summary.json"), "w"), indent=1, default=str)
    return 0


if __name__ == "__main__":
    sys.exit(main())

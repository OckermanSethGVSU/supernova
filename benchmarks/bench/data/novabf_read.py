#!/usr/bin/env python3
"""Benchmark nova-bf's corpus read pipeline without queries, GPU, or torch.

    python -m bench.data.novabf_read CONFIG.yaml --files-from FILES.json --passes 3 \\
        --warmup-files 4
    python -m bench.data.novabf_read CONFIG.yaml --files-from FILES.json --stepped

Uses nova-bf's config loader, environment overrides, and actual reader
pipeline (`nova_bf.compute.read_corpus`). Reads files in the supplied
JSON list in order and discards decoded data.

Dense and sparse columns go through rust_fetch's native dense / sparse
read (`rust_fetch_dense` / `rust_fetch_sparse`); multivector columns through
rust_fetch's column download and pyarrow decode (`rust_fetch_columns`), then
nova-bf's own decode, as the scan reads them. Sparse files are not projected into the query vocabulary
(no queries are loaded). A filtered config also reads the fields its
filters use, as the scan's readers do, without evaluating any filter.

Runs an untimed warm-up followed by timed passes. In stepped mode,
each `pass` command on stdin triggers one timed pass until `end`,
allowing io_tune to alternate nova-bf and harness measurements.

Emits machine-readable `NOVABF_READ` JSON records for resolved settings,
each timed pass, and completion.
"""
from __future__ import annotations

import argparse
import json
import os
import resource
import sys
import time

TAG = "NOVABF_READ "


def emit(rec):
    print(TAG + json.dumps(rec, default=str), flush=True)


def count_fallbacks():
    """Count native reads that fell back from rust_fetch to pyarrow: the dense and sparse reads
    and the column download (multivector and side columns) all return None then. Returns the
    live counter."""
    from nova_bf import io as nio
    n = {"fallbacks": 0}

    def wrap(name):
        real = getattr(nio.Store, name)

        def wrapped(self, *a, **kw):
            r = real(self, *a, **kw)
            if r is None:
                n["fallbacks"] += 1
            return r
        setattr(nio.Store, name, wrapped)
    wrap("read_dense_versioned")
    wrap("read_sparse_versioned")
    wrap("read_columns_fetched")
    return n


def vector_column(cfg):
    """(vector types, the corpus column the searches read): one vector type per tune."""
    vts = sorted({s.vector_type for s in cfg.searches})
    c = cfg.corpus
    col = {"dense": c.dense_column, "sparse": c.sparse_column,
           "multivector": c.multivector_column}.get(vts[0]) if len(vts) == 1 else None
    return vts, col


def one_pass(cfg, files):
    """Read `files` once; returns (rows, files read, seconds to the first file, wall seconds,
    CPU seconds of this process). Setup (config, Store) is not timed, as the harness readers'
    start is not."""
    from nova_bf.compute import read_corpus
    it = read_corpus(cfg, files=files)
    rows = n = 0
    first = None
    c0, t0 = os.times(), time.perf_counter()
    for _gidx, _f, n_rows in it:
        if first is None:
            first = time.perf_counter() - t0
        rows += n_rows
        n += 1
    wall = time.perf_counter() - t0
    c1 = os.times()
    return rows, n, first, wall, (c1.user - c0.user) + (c1.system - c0.system)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("--files-from", required=True, help="JSON list of read paths, in order")
    ap.add_argument("--passes", type=int, default=3)
    ap.add_argument("--warmup-files", type=int, default=4)
    ap.add_argument("--stepped", action="store_true",
                    help="one timed pass per `pass` line on stdin, until `end` (or EOF)")
    a = ap.parse_args(argv)
    from nova_bf import io as nio
    from nova_bf.config import load_config
    cfg = load_config(a.config)
    files = json.load(open(a.files_from))
    print(f"novabf_read: {a.config}: {len(files)} files, the first {files[0] if files else None}",
          file=sys.stderr, flush=True)
    fb = count_fallbacks()
    vts, col = vector_column(cfg)

    def settings():
        # after a read: read_corpus applies the config's rust_fetch and pyarrow settings
        import pyarrow as pa
        p = cfg.params
        emit({"kind": "settings", "io_workers": p.io_workers,
              "window": 2 * nio._NATIVE_READERS["io_workers"],
              "conc": p.rust_fetch_concurrency, "part_mib": p.rust_fetch_part_mib,
              "rust_fetch": nio.rust_fetch_settings(), "rust_fetch_dense": p.rust_fetch_dense,
              "rust_fetch_sparse": p.rust_fetch_sparse,
              "io_thread_count": pa.io_thread_count(), "cpu_thread_count": pa.cpu_count(),
              "corpus": cfg.corpus.path, "vector_types": vts, "column": col,
              "id_column": cfg.corpus.id_column,
              "filter_fields": sorted({c for s in cfg.searches if s.filter
                                       for c in s.filter.fields()}),
              "io_workers_resolved": nio._NATIVE_READERS["io_workers"]})
    # untimed: connections, client, pools (with no warm-up files it still applies the settings)
    one_pass(cfg, files[:a.warmup_files])
    settings()

    def decode_stats():
        get = getattr(nio, "rust_fetch_decode_stats", None)
        return get() if get is not None else {}

    def timed(i):
        fb["fallbacks"] = 0
        before = decode_stats()
        rows, n, first, wall, cpu = one_pass(cfg, files)
        # rust_fetch's decode counters over this pass; its peaks are since the client was
        # made (the warm-up and earlier passes included)
        after = decode_stats()
        stats = {k: v if k.startswith("peak_") else v - before.get(k, 0) for k, v in after.items()}
        emit({"kind": "pass", "pass": i, "rows": rows, "files": n, "first_block_s": first,
              "wall_s": wall, "cpu_s": cpu, "fallbacks": fb["fallbacks"],
              "decode_stats": stats})
    if a.stepped:
        i = 0
        for line in sys.stdin:
            if line.strip() == "end":
                break
            if line.strip() == "pass":
                timed(i)
                i += 1
    else:
        for i in range(a.passes):
            timed(i)
    emit({"kind": "end", "maxrss_GB": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20,
          "torch_imported": "torch" in sys.modules})
    return 0


if __name__ == "__main__":
    sys.exit(main())

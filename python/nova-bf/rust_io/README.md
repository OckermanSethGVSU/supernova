# rust_fetch (nova-bf native I/O)

A Rust extension (`pyo3`, `object_store`, `tokio`) for downloading and decoding corpus data without relying on PyArrow's I/O path.

## Motivation

With an efficient GPU implementation, search workloads can become I/O-bound. On a node with 25 Gbps network bandwidth, PyArrow's S3 transport achieves only 1–1.8 GB/s, while dense vector decoding reaches approximately 2 GB/s. `rust_fetch` saturates the network bandwidth and decodes dense vectors at 6–8 GB/s without holding the GIL.

## Features

- **Transport:** Concurrent ranged reads from S3 or local files directly into caller-provided buffers. Supports retries, timeouts, cancellation, and object version consistency.
- **Dense decoding:** Reads and decodes `list<float32|float16>` Parquet columns directly into row-major arrays. Unsupported layouts fall back to PyArrow.
- **Staging buffers:** Reuses column-chunk buffers across reads to reduce allocation overhead. Retained memory is configurable through `Client(staging_pool_bytes=...)` and can be adjusted as files are read.

## Configuration

Native downloading and dense decoding are enabled by default. Settings are specified in the configuration's `params` block and can be overridden through environment variables.

| Parameter | Environment variable | Default | Description |
|---|---|---|---|
| `rust_fetch_dense` | `NOVA_BF_RUST_FETCH_DENSE` | `true` | Download and decode dense vectors in Rust. |
| `rust_fetch_columns` | `NOVA_BF_RUST_FETCH_COLUMNS` | `true` | Download other corpus columns in Rust; decode with PyArrow. |
| `rust_fetch_concurrency` | `NOVA_BF_RUST_FETCH_CONC` | `128` | Concurrent ranged reads per process. |
| `rust_fetch_part_mib` | `NOVA_BF_RUST_FETCH_PART_MIB` | `16` | Ranged read size in MiB. |
| `rust_fetch_chunks` | `NOVA_BF_RUST_FETCH_CHUNKS` | `8` | Concurrent row groups per file. |
| `rust_fetch_staging_mib` | `NOVA_BF_RUST_FETCH_STAGING_MIB` | `auto` | Retained staging memory in MiB. |
| `rust_fetch_threads` | `NOVA_BF_RUST_FETCH_THREADS` | `auto` | Tokio worker threads, capped at 16 by default. |

Automatic staging capacity is determined by reader concurrency, concurrent row groups, and the largest dense column chunk encountered. Setting it to `0` disables buffer retention.

If the extension is unavailable or a layout is unsupported, nova-bf falls back to PyArrow. Resolved settings are recorded under `rust_fetch` in the run record.

PyArrow remains responsible for corpus listing, query loading, schema validation, output writing, merging, and fallback decoding.

Native and PyArrow paths produce byte-identical results, tested in `python/nova-bf/tests/test_native_dense.py`.

## API

```python
import rust_fetch

c = rust_fetch.Client(region=None, concurrency=64, part_size=16 << 20)
size, etag = c.head("s3://bucket/key")

c.read_ranges_into(
    "s3://bucket/key",
    buf,
    [(src_off, length, dst_off)],
    if_match=etag,
)

out = rust_fetch.read_dense(
    c, "s3://bucket/part-0.parquet", "embedding"
)
```

Errors include `UnsupportedLayout`, `CorruptParquet`, `FileNotFoundError`, and `OSError`. Clients are thread-safe but cannot be shared across forked processes.

## Limitations

- Linux only.
- Callers must validate the Arrow schema separately to guarantee PyArrow-equivalent decoding.
- Active calls must finish or be cancelled before interpreter shutdown.
- Local filesystem reads cannot be interrupted by transport timeouts.

## Build and test

`make bf` installs the extension alongside nova-bf and requires Cargo. Distributed installation is configured in `configs/skypilot/bf.yaml`. `make test` runs both test suites.

To build and test manually from the repository root:

```bash
uv pip install -e python/nova-bf/rust_io

cargo test --manifest-path python/nova-bf/rust_io/Cargo.toml --no-default-features

uv run --directory python/nova-bf --extra dev --with ./rust_io pytest -q rust_io/tests
```

S3 tests require `RUST_FETCH_TEST_S3_ENDPOINT` to point to a MinIO instance.

Rust tests poison staging buffers to detect reads of stale or unfetched bytes. Python tests can enable the same checks using:

```bash
maturin develop --release --features python,pool-poison
```

## Source layout

- `src/core.rs`: Transport and buffer management.
- `src/dense.rs`: Dense Parquet decoder.
- `src/python.rs`: Python bindings.
- `tests/`: Tests, including adversarial Parquet layouts.
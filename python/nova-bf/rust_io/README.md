# rust_fetch

A Rust-based I/O extension for nova-bf, built using `pyo3`, `object_store`, and `tokio`. It provides high-throughput corpus loading and Parquet decoding without relying on PyArrow's I/O path.

## Features

- **Concurrent reads:** Downloads data from S3 or local storage directly into caller-provided buffers, with support for retries, timeouts, cancellation, and object version consistency.
- **Dense decoding:** Decodes FP16 and FP32 Parquet vector columns directly into row-major arrays.
- **Sparse decoding:** Decodes sparse Parquet columns containing integer indices and FP16 or FP32 values directly into CSR arrays.
- **Pipelined execution:** Overlaps column-chunk downloads and decoding: a chunk frees its download slot as soon as its bytes land, and decodes run under their own per-process bound.
- **Buffer reuse:** Retains staging buffers across reads to reduce allocation overhead.
- **Automatic fallback:** Falls back to PyArrow when the extension is unavailable or a Parquet layout is unsupported.

## Configuration

Native downloading and decoding are enabled by default in nova-bf. Settings are specified in the configuration's `params` block and can be overridden through environment variables.

| Parameter | Environment variable | Default | Description |
|---|---|---|---|
| `rust_fetch_dense` | `NOVA_BF_RUST_FETCH_DENSE` | `true` | Native dense vector loading. |
| `rust_fetch_sparse` | `NOVA_BF_RUST_FETCH_SPARSE` | `true` | Native sparse vector loading. |
| `rust_fetch_columns` | `NOVA_BF_RUST_FETCH_COLUMNS` | `true` | Native downloading of other columns, decoded by PyArrow. |
| `rust_fetch_concurrency` | `NOVA_BF_RUST_FETCH_CONC` | `128` | Concurrent ranged reads per process. |
| `rust_fetch_part_mib` | `NOVA_BF_RUST_FETCH_PART_MIB` | `16` | Ranged read size in MiB. |
| `rust_fetch_chunks` | `NOVA_BF_RUST_FETCH_CHUNKS` | `8` | Column chunks downloading at once per file. |
| `rust_fetch_decode_threads` | `NOVA_BF_RUST_FETCH_DECODE_THREADS` | `auto` | Column chunks decoded at once per process (usable CPUs minus tokio workers, at least half the CPUs). |
| `rust_fetch_backlog_mib` | `NOVA_BF_RUST_FETCH_BACKLOG_MIB` | `1024` | Downloaded chunk bytes per process waiting for a decode thread; downloads wait while it is full. Chunks being decoded are bounded by the decode threads instead. |
| `rust_fetch_staging_mib` | `NOVA_BF_RUST_FETCH_STAGING_MIB` | `auto` | Retained staging memory in MiB. |
| `rust_fetch_threads` | `NOVA_BF_RUST_FETCH_THREADS` | `auto` | Tokio worker threads (capped at 16 by default). |

Staging memory is automatically sized from the chunks that can hold a buffer at once (downloading, waiting in the backlog, decoding) and the observed column-chunk sizes. Setting `rust_fetch_staging_mib` to `0` disables buffer retention.

Resolved settings are recorded under `rust_fetch` in the nova-bf run record, with the client's decode counters (`Client.decode_stats()`: pages decompressed in place, through scratch or read uncompressed; dictionary pages and values; peak concurrent decodes; peak backlog bytes) under `rust_fetch.decode_stats`.

## API

```python
import rust_fetch

c = rust_fetch.Client(region=None, concurrency=64, part_size=16 << 20)

# Read object metadata
size, etag = c.head("s3://bucket/key")

# Read directly into a caller-provided buffer
c.read_ranges_into(
    "s3://bucket/key",
    buf,
    [(src_off, length, dst_off)],
    if_match=etag,
)

# Decode dense vectors
out = rust_fetch.read_dense(
    c, "s3://bucket/part-0.parquet", "embedding"
)

# Decode sparse vectors into CSR format
indptr, indices, values, n_cols, null_rows, null_lists = rust_fetch.read_sparse(
    c, "s3://bucket/part-0.parquet", "sparse_embedding"
)
```

## Compatibility and Limitations

- Linux only.
- Native sparse decoding supports signed and unsigned 8-, 16-, and 32-bit indices, stored as 32-bit integers in the output. Legacy-only integer type annotations are not supported.
- Callers must validate the Arrow schema before native decoding.
- Clients are thread-safe but cannot be shared across forked processes.
- Active reads must complete or be cancelled before interpreter shutdown.
- Local filesystem reads cannot be interrupted by transport timeouts.

Unsupported layouts fall back to PyArrow in nova-bf and raise `NativeRefused` in the benchmark harness when using `--read-mode native`.

PyArrow remains responsible for corpus listing, query loading, schema validation, output writing, merging, and fallback decoding. Native and PyArrow decoding are tested for byte-identical results.

## Build and Test

`make bf` builds and installs the extension alongside nova-bf and requires Cargo. Distributed installation is configured in `configs/skypilot/bf.yaml`. Run `make test` to execute both test suites.

To build and test manually from the repository root:

```bash
uv pip install -e python/nova-bf/rust_io

cargo test --manifest-path python/nova-bf/rust_io/Cargo.toml --no-default-features

uv run --directory python/nova-bf --extra dev --with ./rust_io pytest -q rust_io/tests
```

S3 tests require `RUST_FETCH_TEST_S3_ENDPOINT` to point to a MinIO instance.

To enable staging-buffer poisoning in Python tests and detect reads of stale or unfetched data:

```bash
maturin develop --release --features python,pool-poison
```

## Source Layout

| Path | Description |
|---|---|
| `src/core.rs` | Transport and staging-buffer management. |
| `src/dense.rs` | Dense Parquet decoding. |
| `src/sparse.rs` | Sparse Parquet decoding into CSR arrays. |
| `src/python.rs` | Python bindings. |
| `tests/` | Tests, including adversarial Parquet layouts. |
# Brute Force

`nova bf` computes exact top-*k* nearest neighbors as ground truth for evaluating approximate vector search (e.g., recall@k). In distributed runs, workers scan disjoint corpus shards and merge their partial top-*k* results.

![nova bf pipeline: read corpus batches, score on GPU, prune, and merge](../fig/nova_bf_general.png){ .center width="600" }

## Configuration

```yaml
corpus:
  path: s3://my-bucket/dataset/model
  dense_column: dense_embedding

queries:
  path: s3://my-bucket/dataset/model/queries.parquet
  dense_column: dense_embedding
  payload_fields: [text]

output:
  path: s3://my-bucket/dataset/model/eval

params:
  io_workers: 16

searches:
  - name: dense_all
    vector_type: dense
    metric: cosine
    k: 1000
```

Each `searches` entry defines an independent search. Compatible searches share corpus reads. Environment variables support `${VAR}` and `${VAR:-default}` expansion.

### S3 access

By default every S3 path uses the standard AWS credential chain (`AWS_*` environment variables, `~/.aws`, the instance profile). `corpus`, `queries` and `output` each accept an optional `s3:` block that overrides this for that path only, for both pyarrow and the native (`rust_fetch`) reader:

```yaml
corpus:
  path: s3://public-bucket/corpus/?region=us-east-1
  s3: {anonymous: true}                   # unsigned requests, for a public bucket

output:
  path: s3://my-bucket/eval/
  s3:                                     # these credentials, for this path only
    access_key_id: ${OUT_AWS_ACCESS_KEY_ID}
    secret_access_key: ${OUT_AWS_SECRET_ACCESS_KEY}
    session_token: ${OUT_AWS_SESSION_TOKEN}   # optional (STS credentials)
```

A block sets either `anonymous: true` or an `access_key_id` / `secret_access_key` pair (plus an optional `session_token`), never both. Explicit keys replace the credential chain for that path; a session token from the environment is never combined with them. Anonymous requests ignore any credentials in the environment, which matters because a bucket can allow public reads while refusing signed requests from principals it does not know. Pass keys through `${VAR}` rather than writing them into the file; they are never logged, echoed in validation or YAML syntax errors, or written to the manifest. (So that no section's credentials can leak, config validation errors name the field and the problem but never quote the offending value.) Without a session token (long-term keys), delete that line rather than commenting it out: `${VAR}` expansion runs on the whole file, comments included, so an unset variable in a comment still fails. Empty or null key fields (an unset `${VAR:-}`, quoted or not) and the `**********` placeholder a dumped config writes are errors rather than silently becoming anonymous or wrong requests; `s3:` with nothing under it means the default credential chain, the same as leaving it out. The path is parsed exactly as without the block (same keys, region and `AWS_ENDPOINT_URL` handling); credentials embedded in any path (`s3://KEY:SECRET@bucket/...`, with or without a block) and an `s3:` block on a local path are errors, reported when the config is loaded.

`${VAR}` is substituted into the YAML text before parsing, so a value is read as YAML: AWS-format keys are always safe, but a custom secret that looks like a number, boolean, date or `null`, starts with one of `& * ! % @` or a backtick, or contains ` #`, needs quoting (`secret_access_key: "${MY_SECRET}"`).

## Vector types

- `dense`: `list<float32>` vectors with cosine, dot-product, or Euclidean scoring.
- `sparse`: index/value vectors with cosine or dot-product scoring.
- `multivector`: token vectors with ColBERT-style MaxSim scoring.

## Filters

Filters restrict eligible corpus rows using Qdrant-style `must` (AND), `should` (OR), and `must_not` conditions:

```yaml
filter:
  must:
    - field: language
      match: eng
  should:
    - field: source
      match: [wiki, news]
  must_not:
    - field: cost
      range: {gte: 10}
```

Conditions are not nested, each uses one filter type, and null values never match.

### Exact matches

`match` accepts a scalar or a list of alternatives:

```yaml
- field: language
  match: eng
- field: category_id
  match: [3, 7, 12]
```

### Ranges

`range` accepts any combination of `gt`, `gte`, `lt`, and `lte`:

```yaml
- field: cost
  range: {gte: 1, lt: 10}
```

Bounds are read as 64-bit floats, so a bound above 2^53 may be rounded. On an integer field the column values are compared exactly at any size, as Qdrant does on an indexed integer field. A static `match` on an integer field is exact at any size, including `uint64` values of 2^63 and above. A static `match` value must fit its field: numbers for integer and float fields, strings for string fields, `true`/`false` for boolean fields. Anything else, such as `match: "5"` on an integer field, stops the run at start with an error naming the search.

Declare date fields under `corpus.date_fields`. Date bounds use RFC 3339 unless configured otherwise:

```yaml
corpus:
  date_fields: {published_at: rfc3339, crawl_day: "%Y%m%d", ingested_at: epoch_s}

filter:
  must:
    - field: published_at
      range: {gte: "2013-01-01T00:00:00Z"}
```

### Text matches

`match_text` requires every word, in any order. It uses lowercase word tokenization without stemming or stopword removal.

Words are split where Qdrant's `word` tokenizer splits them: a word is a run of the characters Qdrant 1.18.2 keeps inside a token (Unicode alphabetic and numeric characters, measured on every codepoint), so combining vowel signs and circled letters stay inside a word while punctuation, underscores, emoji, and marks such as the Devanagari virama separate words. Each word is then lowercased on its own, exactly as Qdrant does (Rust's full Unicode lowercasing): `İ` becomes `i` followed by a combining dot above, so `istanbul` does not match `İstanbul` (but `İstanbul` and `İSTANBUL` match each other), and a capital `Σ` at the end of a word becomes `ς` (`ΟΔΟΣ` matches `οδος`, not `οδοσ`). "End of a word" is judged within the word: `ΑΣ'Β` gives `ας` and `β`. No differences from Qdrant 1.18.2's `word` tokenizer with `lowercase: true` are known; other Qdrant versions may bundle newer Unicode data.

```yaml
- field: text
  match_text: chronic fatigue syndrome
```

### Per-query filters

`match_from_query`, `range_from_query`, and `match_text_from_query` read values from query columns:

```yaml
filter:
  must:
    - field: tenant_id
      match_from_query: tenant_id
    - field: cost
      range_from_query: {lt: max_budget}
    - field: title
      match_text_from_query: search_phrase
```

Static and per-query conditions can be combined:

```yaml
should:
  - field: is_public
    match: true
  - field: tenant_id
    match_from_query: tenant_id
```

Use separate conditions for literal and query-derived range bounds. Declare per-query dates in `queries.date_fields`.

`match_from_query` needs the corpus field and the query column to hold the same kind of value: integers (any signed width up to `int64`; cast `uint64` columns to `int64`), strings, or booleans, with a list of them allowed on the query side. Other pairs, such as an integer against a float or a string against a number, stop the run at start with an error naming the search; use `range_from_query` for numbers, or cast one column. Date fields must be declared on both sides or neither. `range_from_query` compares as 64-bit floats, so it is exact for integers up to 2^53 (dates and ordinary counts); for larger integer ids use `match_from_query` or a static `range`.

All per-query filters are combined on the GPU, batch by batch. Text conditions are tokenized on the CPU once per file into one row of bits per distinct phrase, and the GPU combines those rows per query. If a file has so many distinct phrases that this table would exceed both the full query-by-row mask and `params.combo_parts_max_bytes` (default 2 GiB; applied per text part, and a filter whose `should` mixes text and per-query structured conditions has two), the phrases are combined on the CPU instead for that file (slower, same results) and a warning names the filter.

## Running

Single GPU:

```bash
nova bf compute my_eval.yaml
```

Distributed:

```bash
nova bf compute my_eval.yaml --num-jobs 8 --job-rank $RANK
nova bf merge my_eval.yaml
```

`nova dist bf` can provision and run distributed workers. Use `--max-files N` for testing only; its output is not full-corpus ground truth.

To compile the GPU kernels ahead of a run (for example during node setup), without scanning anything:

```bash
nova bf precompile my_eval.yaml
```

This runs `compute`'s setup phase alone (see [Kernel precompilation](#kernel-precompilation)) and fills Triton's on-disk kernel cache, so a later `compute` on the same machine loads its kernels instead of compiling them. It needs a CUDA device, and exits non-zero if it cannot plan or a version fails to compile. It assumes each search's query rows form one contiguous block, as `compute` arranges whenever it can, and plans every multivector slice width (`compute` derives the actual width from a corpus sample).

## Output

Each search writes:

```text
{output.path}/bf_<queries-stem>_<name>_k<K>.parquet
```

| Column | Description |
| --- | --- |
| `query_id` | Query identifier |
| `hit_ids` | Ranked corpus IDs |
| `hit_scores` | Corresponding scores |

A manifest records configuration, hardware, code version, and timings.

`timing.setup_seconds` is the setup phase before the scan (kernel precompilation); it is not part of `timing.scan_seconds` or `timing.search_seconds`. The `bf-bench` and `bf-bench-search` log lines carry the same figure as `setup_s`. `params.precompile` records the phase: `mode`, `watch`, `plan_error` (only when no plan could be made), `planned` (kernel versions planned), `built`, of which `setup_compiles` were compiled and `setup_loads` loaded from Triton's disk cache, `failed`, `seconds`, and what the scan still had to build: `scan_compiles`, `scan_loads` and up to 32 `scan_builds` (each `compiled: …` or `loaded: …` with the kernel and its argument types).

For a multivector run, `params` also records `multivector_budget_elements` (the resolved element budget) and the derived `multivector_derived_docs_per_slice` / `multivector_derived_queries_per_tile`.

A run with a multivector search also records the float16 MaxSim prune under `params.kernels.multivector_prune`: `policy`, `permitted`, `calls` ((slice, search) passes that reached the prune with the gate open — each multivector search counts separately, so 3 searches over 100 slices give up to 300), `declined` (of those, scored without it), `launches` (`calls - declined`), `pairs` and `pruned` (query–document pairs), `pruned_fraction`, `uncertified` (certification refusals), `disabled_by_audit` (this run's audit failure, if any), `disabled_by_earlier_audit` (a failure from an earlier run in the same process, which keeps the prune off for this one: every call declines and the audit counters stay at zero), the throughput `gate` decisions (also per (slice, search) pass), and `audit` (its counters when `NOVA_BF_MV_PRUNE_AUDIT` is set, otherwise `{"enabled": false}`). `seconds` appears only with `NOVA_BF_PRUNE_TIMING`, the only setting under which it is measured (`timing_syncs` says which): wall time of the whole prune path summed over `calls` — cosine normalisation, threshold build, scoring (including the one-time certification on first use) and counting, declined calls included — but not the audit's exact re-score. Each rank records its own; `merge` does not combine them.

## IDs and ties

`hit_ids` must match the IDs used when loading the corpus into the vector database. By default, IDs are derived deterministically from file paths and row numbers; alternatively, set `corpus.id_column`.

Exact-score ties use corpus order (`ordinal`, default) or `corpus.id_column`.

## Input validation

Inputs that cannot produce valid ground truth stop the run with an error naming the file, column or field, and the rows involved, rather than failing later or producing wrong results:

| Input | When it is checked | Error |
| --- | --- | --- |
| A static `match: []` (empty list) | Config load | Names the search, the condition (`filter.must[i]` etc.) and the field. An empty MatchAny matches no point, so the condition is always false (or a no-op under `must_not`). `match_from_query` with an empty per-query list is still allowed and matches nothing for that query. |
| A filtered corpus field stored as a list column (`list`, `large_list`, `fixed_size_list`) | First corpus file at start, then every file as it is read | Names the field, the file and the type. List-valued payload fields are not supported: Qdrant matches a point if *any* element matches, and nova-bf does not implement that. |
| A filtered corpus field missing from a file | First corpus file at start, then every file as it is read | Names the field, the file, the columns present and a close spelling if there is one. Write an all-null column where a file has no values, or leave the file out with `corpus.exclude`. |
| A sparse row whose `indices` and `values` lists differ in length | Every corpus and queries file, at decode | Names the file, the row numbers and both lengths. |
| `NaN` or `±inf` in a dense vector, a sparse value or a multivector token | Every corpus file as it is decoded (pyarrow and native readers alike), and every queries file at load | Names the file, the column, the first bad row numbers and the total count: "NaN/inf vectors corrupt results; clean or drop these rows." |

Row numbers count from 0 within the named file. These checks only look at data that is already in memory, plus one footer read of the first corpus file at start, so they add no reads to the scan. A distributed rank only checks the files it reads.

## Performance and tuning

Execution overlaps corpus I/O, CPU decoding, and GPU scoring. Reading and decoding often dominate runtime.

### I/O and batching

- `io_thread_count`: S3 fetch concurrency. For files with many row groups, consider a higher value (e.g., 128) with `io_ranged_get` disabled.
- `io_ranged_get`: parallel range downloads, useful for files with one large row group.
- `rust_fetch_dense` / `rust_fetch_columns` (default `true`): Rust downloads and directly decodes dense vectors; other selected columns are downloaded in Rust and decoded by PyArrow. Unsupported layouts fall back to PyArrow with equivalent output.
- `rust_fetch_concurrency` (default 128), `rust_fetch_part_mib` (16), and `rust_fetch_chunks` (8): tune the native reader. The full Pes2o run used concurrency 512. `NOVA_BF_RUST_FETCH_DENSE`, `_COLUMNS`, `_CONC`, `_PART_MIB`, and `_CHUNKS` override these settings for a run (`0` disables the corresponding read path).
- `cpu_thread_count`: CPU decoding and filtering threads.
- `io_workers`: files processed concurrently.
- `dense_batch_size` / `sparse_batch_size`: bound GPU memory. Both default to 8192 (set `sparse_batch_size: null` for whole-file sparse slices). Values above 8192 bypass the optimized Triton top-*k* selection kernel and may be roughly 4× slower.
- `multivector_budget_mib` (default 8192): the one multivector (MaxSim) batching setting, the size in MiB of the fp32 score block `(query-tile tokens × slice document tokens)`, i.e. `int(MiB × 2²⁰ / 4)` elements. Values from 8192 up are capped at the fused reducer's int32 limit (2³¹ − 1 elements). It budgets scoring scratch only, not peak GPU memory: uploaded tokens, the fp16 prune pass's own block, the output and top-*k* state are extra. The tile shape is derived, not configured: an even split gives each axis about √elements tokens, converted to whole queries per tile and documents per slice with the mean tokens per query and per document (sampled from the worker's first corpus file). The budget is then enforced on the actual ragged token counts; a query is never split across tiles and a document larger than the budget is scored alone. The default has not yet been tuned on a GPU.

### Sparse scoring kernel

`sparse_kernel` selects how sparse searches score a corpus slice:

- `auto` (default): on CUDA, a posting-list Triton kernel scores each slice straight from its per-token document lists and marks query–document pairs that share no token as non-candidates in the same pass. Elsewhere (CPU), the slice uses the existing densify-and-multiply path. Each compiled kernel configuration is spot-checked against cuSPARSE on its first slice; if a check fails or a launch errors, the kernel is switched off for the rest of the run with a warning, and that slice and all later ones use cuSPARSE. A slice that runs out of GPU memory on the kernel path is retried on the cuSPARSE path with a warning; after three in a row the kernel is switched off for the run.
- `posting`: require the kernel; wherever `auto` would decline or fall back, the run fails instead.
- `cusparse`: always densify the slice and multiply with cuSPARSE.

The kernel adds each score's terms in a different order from cuSPARSE, so scores can differ by a few fp32 ULP and exactly tied candidates at the *k*-th position can swap; the candidate set rules are identical. On the 100k-query FineWeb sparse set (dot, *k* = 1000, 40 files on an A10G) it cut scan time from 592 s to 241 s. Under `auto`, slices whose weights are non-finite or large enough to overflow fp32 sums use the cuSPARSE path. The `kernels.sparse_posting_kernel` manifest entry records the policy, launches, self-checks and per-reason declines; `NOVA_BF_NO_SPARSE_POSTING` turns the kernel off for a run.

### Kernel precompilation

nova-bf's GPU kernels are written in Triton, which compiles a separate version of a kernel for each combination of its compile-time settings, its argument dtypes, and properties of the arguments themselves (whether an integer is 1 or a multiple of 16, whether a buffer starts 16-byte aligned). On CUDA, `compute` therefore begins with a setup phase that compiles, before the scan starts, the versions the run's configuration can launch: it plans from the searches, their queries, the slice sizes and the same decisions the scan makes (two-pass, block skipping, pruning), covering every slice width up to the slice size, since tails and filtered slices can have any width. Anything the plan does not cover, such as a fallback taken after a kernel fails, is compiled by the scan and reported by the watcher below. The phase is timed separately (`setup_s` / `timing.setup_seconds`) and does not change any result: the compiled code is the same, only built earlier.

| Variable | Effect |
| --- | --- |
| `NOVA_BF_PRECOMPILE` | `full` (default) runs the setup phase; `off` skips it, so kernels compile during the scan as they are first used. |
| `NOVA_BF_PRECOMPILE_WORKERS` | Compile threads for the setup phase (default 8). Used only where Triton supports parallel compilation safely; otherwise versions compile one at a time. An invalid value warns and uses the default. |
| `NOVA_BF_STRICT_NO_COMPILE` | `1`: a kernel compiled during the scan fails the run at the next file boundary. Versions loaded from Triton's disk cache are logged and counted but not refused. |

Whatever the scan still builds is logged as a warning and recorded under `params.precompile` (see [Output](#output)). Builds are observed through Triton's compilation listener, which reports each build as a real compile or as a load from Triton's on-disk cache. `params.precompile.watch` records whether that worked (`ok`); on a Triton without the listener (`no-listener`) the setup phase still compiles, but builds during the scan cannot be counted, and `NOVA_BF_STRICT_NO_COMPILE` warns that it cannot be enforced instead of refusing. Slice widths are planned up to the configured `dense_batch_size` / `sparse_batch_size`; with no batch size (whole-file slices) up to 8192 rows.

### Two-pass pruning and rescoring

`two_pass` safely excludes candidates unable to enter the top-*k*. Searches with the same vector type and metric share a pass. It requires contiguous query-row selections; interleaved selections disable two-pass for that group.

`two_pass_rescore` controls the second pass:

- `slice`: rescores the queries still live across the full corpus slice with one FP32 GEMM at exactly their count. A GEMM of a different height can sum in a different order, so scores can differ from one-pass scoring in the last bits and near ties can reorder.
- `slice-padded`: `slice` with the GEMM padded to a height that is checked on the device to produce the same bits as the full-height GEMM. Output is bit-identical to one-pass scoring; use it for ground truth that must reproduce one-pass output exactly. It engages only for groups of at least 8192 query rows; smaller groups are scored in one pass.
- `tiles` (default): rescores only potentially competitive query–corpus tiles (typically 128 rows), reducing work as thresholds tighten. It remains pruning-safe, but different summation order can alter scores by floating-point rounding and reorder near ties.

Two-pass scoring engages on the live fraction measured on earlier slices; `slice` and `tiles` have no minimum query count, while `slice-padded` needs 8192 query rows. Tiles mode can fall back to `slice` rescoring when its expected savings are low. It engages when the previous slice's live query–tile fraction is at most 20%; the slice modes use a 50% live-query threshold, and a slice with more than roughly one-third live work can fall back to `slice` rescoring. The `kernels.twopass` manifest records decisions and tile work.

For `tiles` and `slice`, per-score differences are bounded approximately by `2 γ_d Σ|q_i c_i|`, where `γ_d = d × 2⁻²⁴`; near-tied candidates can exchange ranks. Pruning stays safe in every mode, because its bound holds for any FP32 summation order. Results carry `nova_bf.two_pass_rescore=tiles` (or `slice`) metadata, `mixed` for a merge of partials that disagree, and partials of every mode can be merged. Set `NOVA_BF_TWOPASS_RESCORE` or `NOVA_BF_TWOPASS_TILE_THRESHOLD` to override the mode or cutoff. A10G validation (October 16–17, 2026) found exact recall within the derived score tolerance for tiles. Choose `slice-padded` when bitwise agreement with one-pass scoring is required.

`pipeline_pass_one` (default `true`) overlaps the next dense slice's first pass with host-side processing of the previous slice. Decisions still use current thresholds; speculative work may be discarded or rerun. It uses extra GPU memory for one slice and its intermediate results.

In `slice-padded` mode, pipelining preserves bit-identical results. In `slice` and `tiles` modes, additional memory pressure may trigger a different fallback path, changing near-tie ordering. Configure with `NOVA_BF_PIPELINE_PASS_ONE`; the manifest records activity under `kernels.twopass.pipeline_*`. On A10G, measured late-file GPU time decreased from 1.39 to 1.11 seconds per file without output differences (October 16–17, 2026).

### Distributed threshold exchange

`threshold_exchange` (default `true`, disabled automatically for a single worker) shares running score thresholds across workers to improve pruning. Each worker publishes up to `min(k, 2k/N)` top scores per query as downward-rounded FP16. Workers prune against the *k*-th score in the union of their own and peers' lists. Missing or invalid peer updates only reduce pruning effectiveness.

All workers need a shared `output.path` with listing and read permissions. Every `threshold_exchange_refresh_s` (default 5 s), workers poll changed peer files using up to `threshold_exchange_fetch_concurrency` (default 8) concurrent GETs. Files live under `_thresholds/<run-id>/`; the run ID fingerprints the configuration, input files, query vectors, worker count, and code. This scratch directory may be removed after completion.

Each partial records its applied threshold. During `nova bf merge`, the final per-query *k*-th score must meet the largest recorded threshold; a violation fails verification even with force enabled. This protects against inconsistent or stale peer data. Partial files are self-contained, but must be merged with a compatible version aware of `applied_threshold` and `nan_hits`.

If validation fails, rerun the named ranks with `threshold_exchange: false`. Queries affected by invalid (`NaN`/infinite) scores use the recorded `nan_hits` count to reduce the final result length, matching single-node behavior (non-finite input vectors are rejected at read time, see [Input validation](#input-validation), so such scores now come only from finite vectors whose score overflows float32). When exchanging thresholds, missing ranks or mixed runs can invalidate the merge.

For rank retries, prefer the original scoring configuration (GPU, batching, and precision). The rerun tolerance covers exact FP32 cosine scoring, not necessarily dot product, Euclidean distance, TF32, or other scoring-order differences.

### Partial-result trimming

`trim_partials` (default `true`, active only with threshold exchange) refreshes peer thresholds after the final corpus file, then omits local results strictly below the applied external threshold. Ties and queries with `NaN` or `+inf` scores are retained. The threshold is a global top-*k* lower bound, so omitted entries cannot be winners; merge-time threshold verification also covers trimming.

Trimmed partials may contain roughly `k/N` rather than `k` entries per query, reducing merge I/O. Trimmed and untrimmed partials can be combined; the manifest records `params.trim_partials_effective` and per-search trim statistics. Re-running a rank with different scoring hardware or settings can cause small score differences and fail verification; rerun that rank with `threshold_exchange: false` if necessary.

### Precision

`allow_tf32` accelerates matrix multiplication at the cost of exact FP32 scoring.
"""`bench tune`: measure and recommend experiment I/O settings without editing configs.

bench tune EXPERIMENT.yaml [--max-files N] [--rounds N] [--within F] [--seed N] [--out DIR]
                           [--dry-run] [--set KEY=VALUE ...] [-- IO_TUNE_ARGS]

Measures corpus reads without GPU search using bench/data/io_tune.py:
- Network ceiling: download whole objects without decoding.
- Reader pipeline: measure the harness's actual download, decode, and
  shared-memory buffering pipeline.

Default sweep: 4/8/16/32 files in flight (multivector: 2/4, see
IOTUNE_PREFETCH_BY_MODALITY), 512/1024 concurrent GETs, and 16 MiB parts,
plus the experiment's existing `io:` settings.
Arguments after `--` override the sweep grid. Settings run in seeded
random order with three timed passes each by default.

Uses the experiment's corpus listing. File count defaults to `subset.files`
when set, otherwise enough files for a 20-second pass at network line rate
and at least two waves of the largest concurrency setting.

Recommends the cheapest setting (fewest files in flight, then GETs)
whose median throughput reaches:

    (1 - within) * min(network ceiling, best pipeline median)

`--within` defaults to 3%. Settings within their measured pass spread
of the target are reported as close calls. Confirm the recommendation
with a short `bench run` for each system.

nova-bf's actual reader pipeline is also measured at the recommended
setting (`-- --novabf-points all` tests every setting; `none` disables it).
At each compared setting the harness runs again first; once its readers
and ring are released, nova-bf starts and runs its passes, so the two
never hold memory or read at the same time. A warning is issued if
nova-bf falls more than `--within` below the paired harness median. These read-only measurements
represent an upper bound on throughput during search.

Outputs: results/tune/<exp>/<UTC>_<sha>/, containing tune.md, tune.json,
floor.csv, sweep.csv, summary.*, tune.log, manifest.json, and experiment.json.
Prints the recommended `io:` YAML with `chosen_from:` without modifying
the experiment.

Remote execution: `bench launch EXPERIMENT --job tune`, using
`--tune-args="..."` for tuning arguments and `--set` for config overrides.

Dense, sparse and multivector experiments: each times the read path its
own harness legs use (io_tune's CODECS) and nova-bf's read of that column.
Filtered experiments are refused (see IO_TUNE_WHY).
"""

from __future__ import annotations

import datetime
import json
import os
import subprocess
import sys

from bench import experiment as experiment_mod

CB = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # benchmarks
RESULTS = os.path.join(CB, "results")
# the default grid; the experiment's own io point is added to it
IOTUNE_PREFETCH = (4, 8, 16, 32)
# Files in flight per modality where the default grid does not fit. A decoded PubMed multivector
# file is several GB, and each file in flight holds its ring slot plus, in its reader, the
# fetched chunks and pyarrow's decoded table: 16 or 32 in flight would not fit in a g5.8xlarge's
# 128 GB, and 8 is marginal (two ring slots plus a reader's transient memory per file), so the
# grid stops at 4 (the experiment's own point, and any `-- --prefetch` given, still run). io_tune
# also refuses, as an error row, a setting whose ring plus reader memory exceeds what is free.
IOTUNE_PREFETCH_BY_MODALITY = {"multivector": (2, 4)}
IOTUNE_CONC = (512, 1024)
IOTUNE_PART_MIB = (16,)
TUNE_PASSES_DEFAULT = 3       # timed passes per setting, floor included; the median counts
MIN_PASS_S = 20               # default file count: a pass lasts at least this long at line rate
WITHIN_DEFAULT = 0.03         # "within a few percent" of the ceiling (or of the best)
# the modalities the I/O tune refuses, why, and the io sweep to run instead
IO_TUNE_REFUSED = {"filtered": "an io sweep over io.files_in_flight x filter_threads"}
IO_TUNE_WHY = {"filtered": "io_tune times the vector reads alone, without the filter evaluation "
                           "a filtered reader also does"}


def _utc():
    return datetime.datetime.now(datetime.UTC).strftime("%Y%m%dT%H%M%SZ")


def refusal(exp: dict) -> str | None:
    """Why `bench tune` will not tune this experiment, or None."""
    m = exp["modality"]
    if m in IO_TUNE_REFUSED:
        return (f"{m} I/O is not tuned here ({IO_TUNE_WHY[m]}): sweep the `io:` keys on the leg "
                f"runner instead ({IO_TUNE_REFUSED[m]}), then set `io:` by hand")
    ph = [p for p in experiment_mod.placeholders(exp) if not p.startswith("io.")]
    if ph:
        return "placeholder value(s) (TODO) other than io: " + "; ".join(ph)
    return None


def corpus_url(exp: dict) -> str:
    """The corpus as the harness legs read it (leg.harness_args' --corpus)."""
    from bench import leg
    return leg.corpus_url(exp["corpus"])


def _own_point(exp: dict) -> tuple | None:
    """The experiment's own (files_in_flight, gets, part_mib[, window_per_reader]), the window
    only when it is not 1; None while any is a TODO."""
    io = exp.get("io") or {}
    w = io.get("window_per_reader", 1)
    v = (io.get("files_in_flight"), io.get("gets"), io.get("part_mib"), w)
    if not all(isinstance(x, int) and not isinstance(x, bool) for x in v):
        return None
    return v if w != 1 else v[:3]


def grid_args(exp: dict) -> list[str]:
    """io_tune's default grid flags for the experiment's modality."""
    pf = IOTUNE_PREFETCH_BY_MODALITY.get(exp["modality"], IOTUNE_PREFETCH)
    return (["--prefetch", *map(str, pf), "--conc", *map(str, IOTUNE_CONC),
             "--part-mib", *map(str, IOTUNE_PART_MIB)])


def point_args(exp: dict) -> list[str]:
    """The experiment's own io point as an io_tune `--point` (kept whatever grid is given)."""
    own = _own_point(exp)
    return ["--point", *map(str, own)] if own else []


def extra_slots(exp: dict) -> int:
    """The ring slots a GPU leg holds beyond files in flight + 1: one per overlapped copy
    direction of the experiment's `copies:`."""
    c = exp.get("copies") or {}
    return int(bool(c.get("h2d_overlap"))) + int(bool(c.get("d2h_overlap")))


def novabf_system(exp: dict) -> str | None:
    """The experiment's first nova-bf system, or None."""
    return next((n for n, s in exp["systems"].items() if s.get("kind") == "novabf"), None)


def novabf_tune_config(exp: dict, out: str, write: bool = True) -> tuple[str, str, dict] | None:
    """(system, config path, environment) io_tune times nova-bf's own reader with: the config
    the system's leg runs (a `params` knob merged into <out>/configs/novabf_tune.yaml, as
    leg.novabf_config writes it; with `write` False the config file the leg starts from) and the
    ${NOVABF_*} values its leg sets, but for the io ones (no io given here), which io_tune sets
    per setting. None without a nova-bf system."""
    from bench import leg
    name = novabf_system(exp)
    if name is None:
        return None
    sysr = exp["systems"][name]
    cfg = (leg.novabf_config(exp, None, sysr, out, "novabf_tune", os.path.join(out, "novabf_out"))
           if write else sysr["knobs"]["config"])
    text = open(cfg).read()
    env = leg.novabf_config_env(exp, sysr["knobs"], None, text)
    if "${NOVABF_OUT" in text:
        env["NOVABF_OUT"] = os.path.join(out, "novabf_out")   # read_corpus writes nothing
    return name, cfg, env


def io_tune_argv(exp: dict, out: str, max_files: int | None, passes: int, within: float,
                 extra: list[str], seed: int | None = None,
                 novabf_config: str | None = None) -> list[str]:
    """The io_tune argv. `extra` (after `--`) comes last, so its flags override the defaults
    here (a `--prefetch` there replaces the grid's); the experiment's own point stays."""
    c, io = exp["corpus"], exp.get("io") or {}
    a = [corpus_url(exp), "--column", c["column"], "--modality", exp["modality"]]
    if c.get("recursive"):
        a.append("--recursive")
    a += (["--max-files", str(max_files)] if max_files else ["--min-pass-s", str(MIN_PASS_S)])
    a += ["--out", out, "--passes", str(passes),
          "--within", str(within), "--range-scope", io.get("range_scope") or "total",
          "--extra-slots", str(extra_slots(exp))]
    if seed is not None:
        a += ["--seed", str(seed)]
    if novabf_config:
        a += ["--novabf-config", novabf_config]
    return a + grid_args(exp) + point_args(exp) + list(extra)


def own_io_systems(exp: dict) -> list[str]:
    """The systems with an `io:` of their own, which overrides the shared one."""
    return [n for n, s in exp["systems"].items() if s.get("io")]


def exp_file(exp: dict) -> str:
    """The experiment file as recorded: relative to the benchmarks dir when inside it, else its
    absolute path (masked like every recorded path)."""
    f = os.path.abspath(exp["_file"])
    if os.path.commonpath([f, CB]) == CB:
        return os.path.relpath(f, CB)
    return _scrub(f)


def yaml_change(exp: dict, rec: dict, chosen_from: str) -> str:
    """The `io:` change to apply by hand for the recommendation: its readers as
    files_in_flight (nova-bf's io_workers), its ring slots as window_per_reader x readers (the
    harness systems' --prefetch; nova-bf's own window is always 2 x io_workers). A setting whose
    slots are not a whole multiple of its readers has no `io:` form: said so, no change given."""
    from bench.data import io_tune
    io = exp.get("io") or {}
    kn = io_tune.experiment_knobs(rec)
    if kn["window_per_reader"] is None:
        return (f"YAML change ({exp_file(exp)}): none. The recommended setting ({kn['slots']} ring "
                f"slots over {kn['files_in_flight']} readers) is NOT EXPRESSIBLE as `io:`: "
                "io.window_per_reader must be a whole number of slots per reader. Pick an "
                "expressible setting from the table, or set the harness systems' own "
                f"`prefetch: {kn['slots']}` / `workers: {kn['files_in_flight']}` knobs by hand "
                "(these shadow io sweeps of files_in_flight).")
    v = {"files_in_flight": kn["files_in_flight"], "gets": rec["conc"], "part_mib": rec["part_mib"],
         "read_mode": io.get("read_mode") or "native", "range_scope": io.get("range_scope") or "total",
         "window_per_reader": kn["window_per_reader"], "chosen_from": chosen_from}
    flow = ", ".join(f"{k}: {x}" for k, x in v.items())
    lines = [f"YAML change ({exp_file(exp)}, apply by hand and record why):",
             f"  io: {{{flow}}}",
             "  (the shared I/O of every system; confirm with a short `bench run --set io....` "
             "per system)",
             f"  (files_in_flight = reader processes = nova-bf io_workers; the harness systems' "
             f"ring holds window_per_reader x that = {kn['slots']} files (--prefetch); "
             "nova-bf's own window is always 2 x io_workers)"]
    own = own_io_systems(exp)
    if own:
        lines.append(f"  NOTE: {', '.join(own)} set their own `io:`, which overrides this one")
    return "\n".join(lines)


def _scrub(x):
    """A value as a recorded file keeps it: private paths in placeholder form, this machine's
    home directory as ~."""
    from bench import paths
    return paths.home_masked(paths.mask(x))


def _run_dir(root: str) -> str:
    from bench import runner
    d = base = os.path.join(root, f"{_utc()}_{runner.short_sha()}")
    n = 1
    while os.path.exists(d):
        n += 1
        d = f"{base}-{n}"
    return d


def cmd_io(a, exp) -> int:
    """Run io_tune, record it, print the YAML change."""
    from bench import runner
    root = os.path.join(a.results, "tune", exp["name"])
    out = os.path.abspath(a.out) if a.out else _run_dir(root)
    rel = (f"tune/{exp['name']}/{os.path.basename(out)}" if not a.out
           else _scrub(out))
    passes = tune_passes(a, exp)
    max_files = a.max_files or (exp.get("subset") or {}).get("files")
    nbc = novabf_tune_config(exp, out, write=not a.dry_run)
    argv = io_tune_argv(exp, out, max_files, passes, a.within, a.io_tune_args, a.seed,
                        nbc[1] if nbc else None)
    cmd = [sys.executable, "-m", "bench.data.io_tune", *argv]
    if os.path.exists("/usr/bin/time"):
        cmd = ["/usr/bin/time", "-v", *cmd]   # peak memory and wall time in the log
    if a.dry_run:
        print("bench tune --dry-run: would run (cwd " + CB + "):\n  " + " ".join(cmd))
        return 0
    os.makedirs(out, exist_ok=True)
    # what the tune ran on, like a run's manifest (commit, dirty, code / stack sha, node, data
    # listing), and the resolved experiment, before io_tune starts
    with open(os.path.join(out, "manifest.json"), "w") as f:
        json.dump(_scrub(runner.manifest(
            exp, out, ["bench", "tune", *a.argv], a.set, False,
            {"mode": "none (bench tune runs no env check; paper_run.sh's check_env.json covers "
                     "a launched job)"}, a.launch_id)), f, indent=1, sort_keys=True)
    with open(os.path.join(out, "experiment.json"), "w") as f:
        f.write(experiment_mod.dumps(_scrub(exp)))
    log = os.path.join(out, "tune.log")
    with open(log, "w") as f:
        # the legs' thread settings (OMP_NUM_THREADS = the experiment's threads)
        from bench import timing
        p = subprocess.Popen(cmd, cwd=CB, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, env={**os.environ, **timing.leg_env(exp),
                                             **(nbc[2] if nbc else {})})
        for line in p.stdout:
            sys.stdout.write(line)
            f.write(_scrub(line))
        rc = p.wait()
    summ = os.path.join(out, "summary.json")
    s = json.load(open(summ)) if os.path.exists(summ) else {}
    rec = s.get("recommended")
    # io_tune's summaries name the corpus: kept in placeholder form, like every recorded file
    if s:
        with open(summ, "w") as f:
            json.dump(_scrub(s), f, indent=1, default=str)
    import glob
    for lg in glob.glob(os.path.join(out, "novabf_*.log")):   # nova-bf's own output names files
        text = open(lg, errors="replace").read()
        open(lg, "w").write(_scrub(text))
    txt_path = os.path.join(out, "summary.txt")
    txt = _scrub(open(txt_path).read()) if os.path.exists(txt_path) else ""
    if txt:
        open(txt_path, "w").write(txt)
    change = yaml_change(exp, rec, rel) if rec else None
    with open(os.path.join(out, "tune.json"), "w") as f:
        json.dump(_scrub({"experiment": exp["name"], "modality": exp["modality"],
                          "experiment_file": exp_file(exp),
                          "cmd": cmd, "exit": rc, "recommended": rec, "basis": s.get("basis"),
                          "ceiling_GBps": s.get("ceiling_GBps"), "target_GBps": s.get("target_GBps"),
                          "within": s.get("within"), "table": s.get("sweep"),
                          "floor": s.get("floor"), "close_calls": s.get("close_calls"),
                          "seed": s.get("seed"), "sweep_order": s.get("sweep_order"),
                          "floor_order": s.get("floor_order"), "files_rule": s.get("files_rule"),
                          "passes": s.get("passes"), "warnings": s.get("warnings") or [],
                          "novabf_system": nbc[0] if nbc else None, "novabf": s.get("novabf"),
                          "yaml_change": change, "chosen_from": rel}),
                  f, indent=1, sort_keys=True)
    if rc != 0 or not rec:
        print(f"bench tune: io_tune exit {rc}, no recommendation ({log})", file=sys.stderr)
        return rc or 1
    with open(os.path.join(out, "tune.md"), "w") as f:
        f.write(f"# bench tune {exp['name']} ({exp['modality']}: read-only I/O tune, no GPU)\n\n"
                f"```\n{txt}```\n\n"
                f"```\n{change}\n```\n")
    print("\n" + change)
    for t in ((s.get("novabf") or {}).get("table") or []):
        h = t.get("harness")
        print(f"nova-bf ({nbc[0]}) own reader at io_workers {t['io_workers']} (window "
              f"{t['novabf_window']}), {t['conc']} GETs, {t['part_mib']} MiB: "
              f"{1000 * t['GBps']:.0f} MB/s"
              + (f" = {t['pct_of_harness']:.0%} of the harness's {1000 * h['GBps']:.0f} MB/s "
                 f"({t['prefetch']} ring slots, run just before it)" if h else "")
              + ("  BELOW THE HARNESS" if t.get("below") else "")
              + " (read alone: an upper bound of its read speed inside a search)")
    print(f"bench tune: results in {out} (no experiment file was edited)")
    return 0


def tune_passes(a, exp: dict) -> int:
    """Timed passes per setting: --rounds, else a `--set protocol.rounds=N` (what `bench launch
    --job tune --set` reaches), else the default."""
    if a.rounds:
        return a.rounds
    if any(x.split("=", 1)[0].strip() == "protocol.rounds" for x in a.set or []):
        return int(exp["protocol"]["rounds"])
    return TUNE_PASSES_DEFAULT


def build_parser():
    import argparse
    from bench import runner
    ap = argparse.ArgumentParser(prog="bench tune", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("experiment")
    ap.add_argument("--rounds", type=runner.positive_int, default=None,
                    help=f"timed passes per setting, floor included (default {TUNE_PASSES_DEFAULT}, "
                         "or --set protocol.rounds=N; the median counts)")
    ap.add_argument("--max-files", type=runner.positive_int, default=None,
                    help="tune on the first N corpus files (default: subset.files, else the "
                         f"fewest files whose pass lasts {MIN_PASS_S} s at the line rate)")
    ap.add_argument("--within", type=float, default=WITHIN_DEFAULT,
                    help="bar = (1 - within) x min(network ceiling, best median) (default 0.03)")
    ap.add_argument("--seed", type=int, default=None,
                    help="seed of the random setting order (default: a fresh one, recorded)")
    ap.add_argument("--out", default=None, help="output dir (default results/tune/<exp>/<run>)")
    ap.add_argument("--results", default=RESULTS)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--dry-run", action="store_true", help="print the io_tune command only")
    runner.add_launch_id(ap)
    return ap


def parse(argv: list[str]):
    """The parsed arguments; those after `--` (io_tune's) in `io_tune_args`. Exits 2 on a
    bad argument (argparse)."""
    argv = list(argv)
    extra = []
    if "--" in argv:
        i = argv.index("--")
        argv, extra = argv[:i], argv[i + 1:]
    ap = build_parser()
    a = ap.parse_args(argv)
    if not 0 <= a.within < 1:
        ap.error(f"--within {a.within}: a fraction in [0, 1)")
    a.io_tune_args = extra
    a.argv = argv + (["--", *extra] if extra else [])
    return a


# flags `--tune-args` may not carry: the launch sets them itself (results, run id) or has its
# own checked form (--set); a dry run would launch a node that does nothing
LAUNCH_OWNED = {"--results": "the launch sets it", "--out": "the launch sets it",
                "--launch-id": "the launch sets it", "--dry-run": "use `bench launch --dry-run`",
                "--set": "use bench launch's own --set (checked against the experiment)"}
IO_TUNE_OWNED = {"--out": "bench tune sets it"}


def launch_args_refusal(exp_rel: str, args: list[str]) -> str | None:
    """Why `bench launch --tune-args ARGS` is refused before any node starts, or None: a flag
    the launch owns, or flags that bench tune's parser, or io_tune's for the part after `--`,
    rejects."""
    import contextlib
    import io as _io
    extra = args[args.index("--") + 1:] if "--" in args else []
    err = _io.StringIO()
    try:
        with contextlib.redirect_stderr(err):
            t = parse([exp_rel, *args])
            io = None
            if extra:
                from bench.data import io_tune
                io = io_tune.build_parser().parse_args(["CORPUS", "--out", "OUT", *extra])
    except SystemExit:
        msg = err.getvalue().strip().splitlines()
        return "not valid flags: " + (msg[-1] if msg else "see `bench tune --help`")
    # judged on the parsed values, so an abbreviation (argparse takes `--res` for --results)
    # is caught as well
    d = build_parser().parse_args([exp_rel])
    for f, owned in LAUNCH_OWNED.items():
        k = f[2:].replace("-", "_")
        if getattr(t, k) != getattr(d, k):
            return f"bench tune flag {f} is not allowed here: {owned}"
    if io is not None and io.out != "OUT":
        return f"io_tune flag --out is not allowed here: {IO_TUNE_OWNED['--out']}"
    return None


# ---------------------------------------------------------------------------------------------
def main(argv=None) -> int:
    """`bench tune` argument parsing; arguments after `--` go to io_tune."""
    from bench import runner
    a = parse(sys.argv[1:] if argv is None else argv)
    try:
        exp, _, _ = runner._prepare(a.experiment, a)
    except experiment_mod.ExperimentError as exc:
        print(f"bench tune: {exc}", file=sys.stderr)
        return 2
    why = refusal(exp)
    if why:
        print(f"bench tune: {why}", file=sys.stderr)
        return 2
    return cmd_io(a, exp)


if __name__ == "__main__":
    sys.exit(main())

"""`bench tune`: the read-only I/O tune, on CPU against the local fixtures (no GPU, no S3)."""

import glob
import hashlib
import json
import os
import shutil
import subprocess
import sys

import pytest

from bench import experiment as E
from bench import leg as L
from bench import tune as T
from helpers.experiments import _exp

CB = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIX = os.path.join(CB, "tests", "fixtures", "experiments")


def bench(*args, timeout=900):
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "2", "HARNESS_NO_IMDS": "1"}
    return subprocess.run([sys.executable, "-m", "bench", *args], cwd=CB, capture_output=True,
                          text=True, timeout=timeout, env=env)


def _md5(p):
    return hashlib.md5(open(p, "rb").read()).hexdigest()


def _tail(line, flag):
    """The values after the last `flag` in an argv (argparse's last one wins), up to the next
    flag."""
    i = len(line) - line[::-1].index(flag)
    out = []
    while i < len(line) and not line[i].startswith("--"):
        out.append(line[i])
        i += 1
    return out


def _dry(path, *extra):
    p = bench("tune", path, "--dry-run", *extra)
    assert p.returncode == 0, p.stderr
    line = p.stdout.splitlines()[-1].split()
    return line[line.index("bench.data.io_tune") + 1:]


@pytest.mark.slow
def test_io_tune_on_cpu_prints_the_yaml_change_and_edits_nothing(tmp_path):
    f = os.path.join(FIX, "dense.yaml")
    before = _md5(f)
    p = bench("tune", f, "--max-files", "4", "--results", str(tmp_path), "--",
              "--prefetch", "1", "2", "--conc", "8", "--part-mib", "1", "--warmup-files", "1",
              "--seed", "11")
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-2000:]
    assert _md5(f) == before                                   # never edits the experiment
    run, = glob.glob(str(tmp_path / "tune" / "s4_dense" / "*"))
    rec = json.load(open(os.path.join(run, "tune.json")))
    r = rec["recommended"]
    rel = "tune/s4_dense/" + os.path.basename(run)
    want = (f"  io: {{files_in_flight: {r['prefetch']}, gets: {r['conc']}, part_mib: {r['part_mib']}, "
            f"read_mode: native, range_scope: total, window_per_reader: 1, chosen_from: {rel}}}")
    assert want in p.stdout and want in rec["yaml_change"] and rec["chosen_from"] == rel
    for out in ("summary.json", "summary.txt", "sweep.csv", "floor.csv", "tune.log", "tune.md",
                "manifest.json", "experiment.json"):
        assert os.path.exists(os.path.join(run, out)), out
    # the network ceiling was measured, and the table reads against it
    assert rec["ceiling_GBps"] > 0 and rec["basis"] in ("ceiling", "best")
    md = open(os.path.join(run, "tune.md")).read()
    for col in ("files_in_flight", "gets", "part_mib", "MB/s", "min", "max", "% ceiling", "files",
                "wall s", "rule: the cheapest setting whose median"):
        assert col in md, col
    assert "RECOMMENDED: " in md and "ring slots" in md and want in md
    # three passes a setting by default, floor included; the order is seeded and recorded
    assert all(t["n"] == 3 for t in rec["table"]) and all(t["n"] == 3 for t in rec["floor"])
    assert rec["seed"] == 11 and rec["passes"] == 3
    assert sorted(map(tuple, rec["sweep_order"])) == [(1, 8, 1), (2, 8, 1), (2, 64, 16)]
    assert rec["ceiling_GBps"] == max(t["GBps"] for t in rec["floor"])
    m = json.load(open(os.path.join(run, "manifest.json")))
    assert m["experiment"] == "s4_dense" and "commit" in m and "dirty" in m and "node" in m
    assert "code_sha" in m and "stack_sha" in m and m["files"] and m["data"]["corpus"]["n_files"] == 4
    cmd = rec["cmd"]
    assert cmd[cmd.index("--passes") + 1] == "3"
    # recorded files keep no home directory
    home = os.path.expanduser("~")
    for out in ("tune.json", "tune.md", "summary.json", "summary.txt"):
        assert home not in open(os.path.join(run, out)).read(), out


def test_the_dry_run_reads_the_corpus_the_legs_read(tmp_path):
    """the corpus URL, listing and GET scope are the harness legs' own; the grid adds the
    experiment's io point (Coyo's 64 files in flight); nothing is written"""
    path = E.path_of("dense_coyo")
    tail = _dry(path, "--results", str(tmp_path))
    exp = E.load(path)
    faiss = L.harness_args(exp, exp["searches"][0], exp["systems"]["faiss"], str(tmp_path), "t")
    assert tail[0] == faiss[faiss.index("--corpus") + 1]       # same URL, region included
    assert "--recursive" in tail and "--corpus-recursive" in faiss
    assert _tail(tail, "--range-scope") == [faiss[faiss.index("--range-scope") + 1]]
    # one extra ring slot per overlapped copy direction, as the GPU legs hold
    n_overlap = sum(f in faiss for f in ("--h2d-overlap", "--d2h-overlap"))
    assert _tail(tail, "--extra-slots") == [str(n_overlap)] and n_overlap == 2
    # no file count given: io_tune picks the files for a pass of at least MIN_PASS_S at line rate
    assert "--max-files" not in tail and _tail(tail, "--min-pass-s") == [str(T.MIN_PASS_S)]
    assert _tail(tail, "--passes") == ["3"] and _tail(tail, "--within") == ["0.03"]
    assert _tail(tail, "--prefetch") == ["4", "8", "16", "32"]
    assert _tail(tail, "--point") == ["64", "512", "16"]       # Coyo's own setting
    assert _tail(tail, "--conc") == ["512", "1024"] and _tail(tail, "--part-mib") == ["16"]
    assert not os.listdir(tmp_path)


def test_rounds_within_and_extra_args():
    path = E.path_of("dense_pes2o")
    tail = _dry(path, "--rounds", "5", "--within", "0.05", "--max-files", "64", "--seed", "9")
    assert _tail(tail, "--passes") == ["5"] and _tail(tail, "--within") == ["0.05"]
    assert _tail(tail, "--seed") == ["9"]
    # `--set protocol.rounds=N` (what `bench launch --job tune --set` reaches) is the passes
    assert _tail(_dry(path, "--set", "protocol.rounds=2"), "--passes") == ["2"]
    assert _tail(_dry(path, "--set", "protocol.rounds=2", "--rounds", "4"), "--passes") == ["4"]
    assert _tail(tail, "--max-files") == ["64"] and "--recursive" not in tail
    # subset.files (what `bench launch --job tune --set` can reach) is the default file count
    assert _tail(_dry(path, "--set", "subset.files=32"), "--max-files") == ["32"]
    assert _tail(_dry(path, "--set", "subset.files=32", "--max-files", "8"), "--max-files") == ["8"]
    assert _tail(tail, "--point") == ["4", "512", "16"]           # Pes2o's own setting
    # io_tune flags after `--` override the defaults (last wins); the own point stays
    tail = _dry(path, "--", "--prefetch", "2", "--conc", "64", "--passes", "7")
    assert _tail(tail, "--prefetch") == ["2"] and _tail(tail, "--conc") == ["64"]
    assert _tail(tail, "--passes") == ["7"] and _tail(tail, "--point") == ["4", "512", "16"]
    p = bench("tune", path, "--dry-run", "--within", "1.5")
    assert p.returncode == 2 and "--within" in p.stderr


def test_io_todos_are_what_it_tunes_other_todos_and_modalities_are_refused():
    # dense PubMed's io is TODO: tuned on the default grid alone
    tail = _dry(E.path_of("dense_pubmed"))
    assert _tail(tail, "--prefetch") == ["4", "8", "16", "32"] and "--point" not in tail
    p = bench("tune", E.path_of("dense_coyo"), "--dry-run", "--set", "queries.nq=TODO")
    assert p.returncode == 2 and "queries.nq" in p.stderr
    # filtered is still refused, with the io sweep to run instead
    p = bench("tune", E.path_of("filtered_structured"), "--dry-run")
    assert p.returncode == 2 and "not tuned here" in p.stderr and "filter_threads" in p.stderr, p.stderr
    p = bench("tune", os.path.join(FIX, "sweep_sparse.yaml"), "--dry-run")
    assert p.returncode == 2 and "sweep file" in p.stderr


def test_sparse_and_multivector_are_tuned_on_their_own_read_path():
    """no longer refused: io_tune reads the experiment's modality (its harness legs' codec) and
    times nova-bf with the system's own config; multivector's grid stops at 4 files in flight,
    sparse keeps the dense grid; the experiment's own point is kept"""
    for name, grid in (("sparse_fineweb", ["4", "8", "16", "32"]),
                       ("multivector_pubmed", ["2", "4"])):
        exp = E.load(E.path_of(name))
        tail = _dry(E.path_of(name), "--set", "corpus.path=s3://DUMMY/c/")
        assert _tail(tail, "--modality") == [exp["modality"]], name
        assert _tail(tail, "--column") == [exp["corpus"]["column"]], name
        assert _tail(tail, "--prefetch") == grid and _tail(tail, "--point") == ["4", "512", "16"]
        assert _tail(tail, "--novabf-config")[0].endswith(
            os.path.basename(exp["systems"]["novabf"]["knobs"]["config"])), name
    # bench run's io placeholder hint now offers the tune for these too, never for filtered
    from bench import runner
    for m, offered in (("sparse", True), ("multivector", True), ("dense", True), ("filtered", False)):
        assert ("bench tune EXPERIMENT" in runner.io_hint({"modality": m}, ["io.gets"])) is offered


def test_bench_run_points_dense_io_placeholders_at_tune(tmp_path):
    p = bench("run", E.path_of("dense_pubmed"), "--dev", "--results", str(tmp_path))
    assert p.returncode == 2 and "io.files_in_flight" in p.stderr
    assert "`bench tune EXPERIMENT`" in p.stderr and "an io sweep over io.*" in p.stderr


def test_the_yaml_change_names_systems_with_their_own_io():
    exp = E.load(E.path_of("dense_coyo"))
    rec = {"prefetch": 8, "workers": 8, "conc": 1024, "part_mib": 16}
    txt = T.yaml_change(exp, rec, "tune/dense_coyo/x")
    # window_per_reader always given, so applying the change resets Coyo's 2 when the pick is 1
    assert ("io: {files_in_flight: 8, gets: 1024, part_mib: 16, read_mode: native, "
            "range_scope: total, window_per_reader: 1, chosen_from: tune/dense_coyo/x}") in txt
    assert "NOTE" not in txt
    exp["systems"]["cuvs"]["io"] = {"files_in_flight": 4}
    assert "NOTE: cuvs set their own `io:`" in T.yaml_change(exp, rec, "x")


MASKED_EXP = """
name: s4_masked
modality: dense
corpus: {path: "CORPUS", column: embedding}
queries: {path: "QUERIES", column: embedding, nq: 300}
search: {k: 10, metric: cosine}
io: {files_in_flight: 2, gets: 64, part_mib: 16}
threads: 2
search_name: dense
systems:
  cpu: stock
  novabf: {system: novabf, config: nb.yaml}
protocol: {rounds: 2}
"""


@pytest.mark.slow
def test_recorded_files_keep_neither_the_private_path_nor_the_home_dir(tmp_path):
    """the corpus sits under ${READ}, which is inside the home directory, and the experiment
    names it in full: tune.log, summary.*, tune.json, tune.md, manifest.json and experiment.json
    name it only as ${READ}, and no home path is left"""
    home = tmp_path / "home"
    read = home / "datasets" / "privatename"
    shutil.copytree(os.path.join(CB, "tests", "fixtures", "novabf", "dense", "corpus"), read / "corpus")
    exp = tmp_path / "masked.yaml"
    # the corpus written out in full (not as ${READ}): every recorded file must still mask it
    # and the queries in the home dir, outside ${READ}: only the home masking hides them
    shutil.copy(os.path.join(CB, "tests", "fixtures", "novabf", "dense", "queries.parquet"),
                home / "queries.parquet")
    shutil.copy(os.path.join(FIX, "nb_dense.yaml"), tmp_path / "nb.yaml")
    exp.write_text(MASKED_EXP.replace("CORPUS", str(read / "corpus"))
                   .replace("QUERIES", str(home / "queries.parquet")))
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "1",
           "HARNESS_NO_IMDS": "1", "HOME": str(home), "BENCH_READ": str(read)}
    p = subprocess.run([sys.executable, "-m", "bench", "tune", str(exp), "--results",
                        str(home / "res"), "--max-files", "4", "--", "--prefetch", "1",
                        "--conc", "8", "--part-mib", "1", "--passes", "1", "--warmup-files", "0"],
                       cwd=CB, capture_output=True, text=True, timeout=600, env=env)
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-2000:]
    assert str(read) in p.stdout                               # the terminal shows the real one
    run, = glob.glob(str(home / "res" / "tune" / "s4_masked" / "*"))
    for out in ("tune.log", "summary.json", "summary.txt", "tune.json", "tune.md", "manifest.json",
                "experiment.json"):
        text = open(os.path.join(run, out)).read()
        assert "privatename" not in text and str(home) not in text, out
    for out in ("tune.log", "summary.json", "summary.txt", "tune.json"):
        assert "${READ}" in open(os.path.join(run, out)).read(), out
    # nova-bf's own reader ran, and its log (which names the files) is masked too
    logs = glob.glob(os.path.join(run, "novabf_*.log"))
    assert logs and json.load(open(os.path.join(run, "tune.json")))["novabf"]["table"]
    for lg in logs:
        text = open(lg).read()
        assert "${READ}" in text and "privatename" not in text and str(home) not in text
    assert not glob.glob(os.path.join(run, "novabf_files*"))
    # io_tune ran with the legs' thread count (the experiment's threads), not the caller's
    assert json.load(open(os.path.join(run, "summary.json")))["omp_num_threads"] == "2"
    # the passes io_tune ran (`-- --passes 1` over bench tune's default) are the ones recorded
    assert json.load(open(os.path.join(run, "tune.json")))["passes"] == 1


class _FakeIoTune:
    """Stands in for the io_tune process: writes the summary a run with floor warnings and
    two passes would. Any other process (git, for the manifest) runs for real."""
    real = subprocess.Popen

    def __new__(cls, cmd, **kw):
        if "bench.data.io_tune" not in cmd:
            return cls.real(cmd, **kw)
        return super().__new__(cls)

    def __init__(self, cmd, **kw):
        out = cmd[cmd.index("--out") + 1]
        rec = {"prefetch": 2, "workers": 2, "conc": 64, "part_mib": 16, "readers": 2, "n": 2,
               "GBps": 1.0, "GBps_min": 1.0, "GBps_max": 1.0, "wall_s": 1.0, "ring_GB": 0.1,
               "mem_peak_GB": 1.0}
        nb = {"prefetch": 2, "workers": 2, "conc": 64, "part_mib": 16, "io_workers": 2,
              "novabf_window": 4, "GBps": 0.5, "harness": rec, "pct_of_harness": 0.5,
              "below": True}
        json.dump({"recommended": rec, "sweep": [rec], "floor": [], "passes": 2,
                   "basis": "best", "within": 0.03, "warnings": ["every floor setting failed"],
                   "novabf": {"config": cmd[cmd.index("--novabf-config") + 1], "table": [nb]}},
                  open(os.path.join(out, "summary.json"), "w"))
        open(os.path.join(out, "summary.txt"), "w").write("WARNING: every floor setting failed\n")
        self.stdout = iter(["io_tune ran\n"])

    def wait(self):
        return 0


def test_tune_json_records_what_io_tune_ran_and_its_warnings(tmp_path, monkeypatch, capsys):
    """the passes io_tune reports (not bench tune's own count) and its floor warnings, which
    the launch sync flags"""
    monkeypatch.setattr(T.subprocess, "Popen", _FakeIoTune)
    assert T.main([os.path.join(FIX, "dense.yaml"), "--results", str(tmp_path), "--rounds", "5"]) == 0
    run, = glob.glob(str(tmp_path / "tune" / "s4_dense" / "*"))
    t = json.load(open(os.path.join(run, "tune.json")))
    assert t["passes"] == 2 and t["warnings"] == ["every floor setting failed"]
    assert "WARNING: every floor setting failed" in open(os.path.join(run, "tune.md")).read()
    from bench import launch as LA
    assert LA.tune_notes(run) == ["every floor setting failed"] and LA.tune_verdict(run) == []
    # nova-bf's own reader, timed with the experiment's nova-bf system, recorded and printed
    assert t["novabf_system"] == "novabf" and t["novabf"]["table"][0]["below"]
    out = capsys.readouterr().out
    assert ("nova-bf (novabf) own reader at io_workers 2 (window 4), 64 GETs, 16 MiB: 500 MB/s "
            "= 50% of the harness's 1000 MB/s (2 ring slots, run just before it)  BELOW THE "
            "HARNESS (read alone: an upper bound of its read speed inside a search)") in out


def test_the_experiment_file_is_named_inside_the_repo_or_masked(tmp_path, monkeypatch):
    assert T.exp_file({"_file": os.path.join(FIX, "dense.yaml")}) == os.path.relpath(
        os.path.join(FIX, "dense.yaml"), CB)
    monkeypatch.setenv("HOME", str(tmp_path))
    assert T.exp_file({"_file": str(tmp_path / "x.yaml")}) == "~/x.yaml"   # never ../../..


def test_the_yaml_change_names_readers_and_slots_in_the_experiments_knobs():
    """64 ring slots over 32 readers is files_in_flight 32 + window_per_reader 2, never
    files_in_flight 64; slots that are not a multiple of the readers get no io change"""
    exp = E.load(E.path_of("dense_coyo"))
    txt = T.yaml_change(exp, {"prefetch": 64, "workers": 32, "conc": 512, "part_mib": 16}, "x")
    assert ("io: {files_in_flight: 32, gets: 512, part_mib: 16, read_mode: native, "
            "range_scope: total, window_per_reader: 2, chosen_from: x}") in txt
    assert "2 x io_workers" in txt and "64 files (--prefetch)" in txt
    txt = T.yaml_change(exp, {"prefetch": 48, "workers": 32, "conc": 512, "part_mib": 16}, "x")
    assert "NOT EXPRESSIBLE" in txt and "io: {" not in txt and "prefetch: 48" in txt


def test_the_own_point_carries_the_window_only_when_set():
    exp = _exp("dense_coyo", ["io.files_in_flight=32", "io.window_per_reader=2"])
    assert T.point_args(exp) == ["--point", "32", "512", "16", "2"]
    tail = _dry(E.path_of("dense_coyo"), "--set", "io.files_in_flight=32",
                "--set", "io.window_per_reader=2")
    assert _tail(tail, "--point") == ["32", "512", "16", "2"]
    assert T.point_args(_exp("dense_coyo")) == ["--point", "64", "512", "16"]


def test_the_corpus_url_is_the_legs_own_local_paths_take_no_region(tmp_path):
    exp = _exp("dense_coyo", ["corpus.path=/opt/dlocal/coyo/"])
    faiss = L.harness_args(exp, exp["searches"][0], exp["systems"]["faiss"], str(tmp_path), "t")
    assert T.corpus_url(exp) == faiss[faiss.index("--corpus") + 1] == "/opt/dlocal/coyo/"
    exp = _exp("dense_coyo", ["corpus.path=s3://b/coyo/"])
    assert T.corpus_url(exp) == "s3://b/coyo/?region=us-east-1"


def test_novabf_is_timed_with_the_config_and_variables_its_leg_uses(tmp_path):
    """the nova-bf system's config file and the ${NOVABF_*} its leg sets, but for the io ones
    (io_tune sets those per setting); a `params` knob is merged as the leg merges it"""
    path = E.path_of("dense_coyo")
    exp = E.load(path)
    tail = _dry(path, "--results", str(tmp_path))
    assert _tail(tail, "--novabf-config") == [exp["systems"]["novabf"]["knobs"]["config"]]
    name, cfg, env = T.novabf_tune_config(exp, str(tmp_path / "o"))
    spec = L.plan(exp, exp["searches"][0]["name"], "novabf", 1, str(tmp_path / "run"))
    assert name == "novabf" and cfg == exp["systems"]["novabf"]["knobs"]["config"]
    io_vars = {"NOVABF_IO_WORKERS", "NOVABF_RUST_FETCH_CONC", "NOVABF_RUST_FETCH_PART_MIB"}
    leg_cfg_vars = {k: v for k, v in spec["env_add"].items()
                    if k.startswith("NOVABF_") and k not in io_vars | {"NOVABF_OUT",
                                                                       "NOVABF_WARMUP_FILES"}}
    assert {k: env[k] for k in leg_cfg_vars} == leg_cfg_vars and "NOVABF_CORPUS" in env
    assert not io_vars & set(env) and env["NOVABF_OUT"].startswith(str(tmp_path / "o"))
    exp = _exp("dense_coyo", ["systems.novabf.params.cpu_thread_count=3"])
    _, cfg, _ = T.novabf_tune_config(exp, str(tmp_path / "o2"))
    assert cfg == str(tmp_path / "o2" / "configs" / "novabf_tune.yaml")
    import yaml
    assert yaml.safe_load(open(cfg))["params"]["cpu_thread_count"] == 3
    # no nova-bf system: nothing to time
    del exp["systems"]["novabf"]
    assert T.novabf_tune_config(exp, str(tmp_path / "o3")) is None


@pytest.mark.slow
@pytest.mark.parametrize("modality", ["sparse", "multivector"])
def test_io_tune_on_cpu_for_sparse_and_multivector(tmp_path, modality):
    """the dense procedure on the local fixtures: network ceiling, the harness read of the
    modality's column at each setting, nova-bf's own read pass at the recommendation, and the
    same tables in tune.md, labelled with the modality"""
    import csv
    f = os.path.join(FIX, f"{modality}.yaml")
    p = bench("tune", f, "--max-files", "4", "--rounds", "2", "--results", str(tmp_path), "--",
              "--prefetch", "1", "2", "--conc", "8", "--part-mib", "1", "--warmup-files", "1",
              "--seed", "3")
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-2000:]
    run, = glob.glob(str(tmp_path / "tune" / f"s4_{modality}" / "*"))
    rec = json.load(open(os.path.join(run, "tune.json")))
    assert rec["modality"] == modality and rec["ceiling_GBps"] > 0 and rec["recommended"]
    exp = E.load(f)
    assert rec["cmd"][rec["cmd"].index("--modality") + 1] == modality
    assert rec["cmd"][rec["cmd"].index("--column") + 1] == exp["corpus"]["column"]
    md = open(os.path.join(run, "tune.md")).read()
    assert md.startswith(f"# bench tune s4_{modality} ({modality}: read-only I/O tune")
    switch = {"sparse": "rust_fetch_sparse", "multivector": "rust_fetch_columns"}[modality]
    for col in ("network ceiling", "ring slots", "% ceiling", "RECOMMENDED: ",
                f"{switch}: true", "nova-bf io_workers", "YAML change"):
        assert col in md, col
    rows = list(csv.DictReader(open(os.path.join(run, "sweep.csv"))))
    n = {r["rows"] for r in rows}
    assert len(n) == 1 and {r["system"] for r in rows} == {"harness", "harness_paired", "novabf"}
    assert all(r["fallbacks"] == "0" and not r.get("error") for r in rows)

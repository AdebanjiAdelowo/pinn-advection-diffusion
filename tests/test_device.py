"""Tests for device handling, sample identity, portable checkpoints, output
protection, the absence of a result cache, provenance and timing helpers.

Accelerator tests are skipped when no accelerator is available.
"""

import inspect
import json
import sys
from pathlib import Path

import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import device as devlib
import diagnostics
import pinn
import plot_ab
import run_ab
import runs as runlib
import smoke
from device import StepTimer, resolve_device, synchronize
from pinn import PINN, T

ACCELERATOR = "cuda" if devlib.cuda_available() else "mps" if devlib.mps_available() else None
needs_accelerator = pytest.mark.skipif(ACCELERATOR is None, reason="no CUDA or MPS device")

# sha256 of the committed historical results: these files are immutable.
HISTORICAL_SHA256 = {
    "pinn_result.png": "dbe667f0695d639694e6bf46eee4c322712d9a79d3be97a137c2d1beb74294a1",
    "results/ab_results.csv": "7f91693edf81619e876a06979ac869563d33878f55c3374eb0f6d1b9091a1b42",
    "results/ab_results.json": "881361f724e8feb1afc84b6ed279771c27d9c119ed9b9c31f95b5df465d100b6",
    "results/ab_results_30000epochs.csv": "0bd90a0cc8451bb26dc773a8821fbadd29d3c6d95e3d7f8baabfa54d9cb824b4",
    "results/ab_results_30000epochs.json": "84e80f4d4e4877b201712c30e9fd360aad5378b7d4041affb13f6b620fa5851c",
    "results/ab_seeds.png": "90e6cb1384dcff152ffb3541227f71ae60db7365942d447d4db9cadf38ff5bd2",
    "results/periodicity_mismatch.png": "799aeae61e652c7424f6f43850cfe7dd1352df6b9ad823b8d035171f33c54597",
}


def _no_accelerators(monkeypatch, cuda=False, mps=False):
    monkeypatch.setattr(devlib, "cuda_available", lambda: cuda)
    monkeypatch.setattr(devlib, "mps_available", lambda: mps)


def _ab(tmp_path, *extra):
    return run_ab.main(["--seeds", "0", "--formulations", "A", "--results-root", str(tmp_path),
                        "--run-id", "r", *extra])


# --- device resolution -------------------------------------------------------

def test_cpu_is_the_default_everywhere():
    assert devlib.DEFAULT == "cpu"
    assert inspect.signature(pinn.train).parameters["device"].default == "cpu"
    assert inspect.signature(resolve_device).parameters["name"].default == "cpu"
    for fn in (diagnostics.all_metrics, diagnostics.accuracy_metrics, diagnostics.pde_residual_metrics,
               diagnostics.initial_condition_metrics, diagnostics.periodicity_diagnostics,
               pinn.sample_batch, pinn.load_checkpoint):
        assert inspect.signature(fn).parameters["device"].default == "cpu"
    model = pinn.train(n_epochs=1, verbose=False, seed=0)
    assert all(p.device.type == "cpu" for p in model.parameters())


def test_explicit_cpu_resolution():
    assert resolve_device("cpu") == torch.device("cpu")
    assert resolve_device(torch.device("cpu")) == torch.device("cpu")


def test_unavailable_explicit_cuda_fails(monkeypatch):
    _no_accelerators(monkeypatch, mps=True)
    with pytest.raises(RuntimeError, match="CUDA is not available"):
        resolve_device("cuda")
    with pytest.raises(RuntimeError, match="CUDA is not available"):
        pinn.train(n_epochs=1, verbose=False, device="cuda")


def test_unavailable_explicit_mps_fails(monkeypatch):
    _no_accelerators(monkeypatch, cuda=True)
    with pytest.raises(RuntimeError, match="MPS is not available"):
        resolve_device("mps")


def test_unknown_device_fails():
    with pytest.raises(ValueError, match="unknown device"):
        resolve_device("gpu")


@pytest.mark.parametrize("cuda, mps, expected", [(True, True, "cuda"), (True, False, "cuda"),
                                                 (False, True, "mps"), (False, False, "cpu")])
def test_auto_resolution_order(monkeypatch, cuda, mps, expected):
    _no_accelerators(monkeypatch, cuda=cuda, mps=mps)
    assert resolve_device("auto").type == expected


def test_auto_is_never_a_default():
    for main in (pinn.main, run_ab.main, plot_ab.main, smoke.main):
        assert 'default="cpu"' in inspect.getsource(main)
        assert 'default="auto"' not in inspect.getsource(main)


# --- synchronisation and timing ----------------------------------------------

def test_synchronize_calls_the_matching_backend(monkeypatch):
    calls = []
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a: calls.append("cuda"))
    monkeypatch.setattr(torch.mps, "synchronize", lambda *a: calls.append("mps"))
    synchronize("cpu")
    assert calls == []
    synchronize(torch.device("cuda"))
    synchronize("mps")
    assert calls == ["cuda", "mps"]


def test_step_timer_synchronises_block_ends_and_excludes_warmup(monkeypatch):
    calls = []
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a: calls.append("cuda"))
    timer = StepTimer("cuda", block=10, warmup=20)
    for epoch in range(45):
        timer.begin_step()
        timer.end_step(flush=epoch == 0 or epoch == 44)
    # blocks: [0], [1..10], [11..20], [21..30], [31..40], [41..44]
    assert [(first, n) for first, n, _ in timer.blocks] == [(0, 1), (1, 10), (11, 10), (21, 10),
                                                            (31, 10), (41, 4)]
    assert len(calls) == 2 * len(timer.blocks)  # one synchronisation at each end of each block
    s = timer.summary()
    assert s["blocks_timed"] == 3 and s["steps_timed"] == 24 and s["warmup_steps_excluded"] == 20
    assert s["min_step_s"] <= s["median_step_s"] <= s["max_step_s"]


def test_step_timer_without_post_warmup_blocks_reports_none():
    timer = StepTimer("cpu", block=10, warmup=100)
    for _ in range(20):
        timer.begin_step()
        timer.end_step()
    assert timer.summary()["median_step_s"] is None


def test_timer_does_not_change_training():
    plain = pinn.train(n_epochs=12, seed=3, verbose=False)
    timed = pinn.train(n_epochs=12, seed=3, verbose=False, timer=StepTimer("cpu", block=5, warmup=0))
    assert all(torch.equal(p, q) for p, q in zip(plain.parameters(), timed.parameters()))


def test_memory_stats_keep_backends_apart():
    assert devlib.memory_stats("cpu") == dict(backend="cpu", note="not measured")
    if devlib.mps_available():
        m = devlib.memory_stats("mps")
        assert m["backend"] == "mps" and "peak_allocated_bytes" not in m


# --- CPU regression and sampling ---------------------------------------------

def test_explicit_cpu_device_is_bitwise_the_default_path():
    a = pinn.train(n_epochs=10, seed=11, verbose=False)
    b = pinn.train(n_epochs=10, seed=11, verbose=False, device="cpu")
    assert all(torch.equal(p, q) for p, q in zip(a.parameters(), b.parameters()))


def test_sample_batch_is_the_original_cpu_rng_sequence():
    torch.manual_seed(5)
    x_ic, t_ic, t_bc, x_pde, t_pde = pinn.sample_batch()
    torch.manual_seed(5)
    assert torch.equal(x_ic, torch.rand(200, 1))
    assert torch.equal(t_bc, torch.rand(100, 1) * T)
    assert torch.equal(x_pde.detach(), torch.rand(2000, 1))
    assert torch.equal(t_pde.detach(), torch.rand(2000, 1) * T)
    assert torch.equal(t_ic, torch.zeros(200, 1))
    assert x_pde.is_leaf and t_pde.is_leaf and x_pde.requires_grad and t_pde.requires_grad


@needs_accelerator
def test_sampled_points_and_initialisation_are_identical_on_the_accelerator():
    torch.manual_seed(9)
    cpu = pinn.sample_batch("cpu")
    after_cpu = torch.rand(1)
    torch.manual_seed(9)
    acc = pinn.sample_batch(ACCELERATOR)
    after_acc = torch.rand(1)
    assert all(b.device.type == ACCELERATOR for b in acc)
    assert all(torch.equal(a.detach(), b.detach().cpu()) for a, b in zip(cpu, acc))
    assert torch.equal(after_cpu, after_acc), "the accelerator path consumed the CPU RNG differently"
    assert acc[3].is_leaf and acc[4].is_leaf and acc[3].requires_grad and acc[4].requires_grad
    a = pinn.train(n_epochs=0, seed=4, verbose=False)
    b = pinn.train(n_epochs=0, seed=4, verbose=False, device=ACCELERATOR)
    assert all(q.device.type == ACCELERATOR and torch.equal(p, q.cpu())
               for p, q in zip(a.parameters(), b.parameters()))


@needs_accelerator
@pytest.mark.parametrize("derivative_bc", [False, True])
def test_short_accelerator_training_is_finite_and_tracks_cpu(derivative_bc):
    kw = dict(n_epochs=5, derivative_bc=derivative_bc, seed=2, verbose=False, return_history=True)
    cpu_model, cpu_hist = pinn.train(**kw)
    acc_model, acc_hist = pinn.train(**kw, device=ACCELERATOR)
    assert all(p.device.type == ACCELERATOR and torch.isfinite(p).all() for p in acc_model.parameters())
    # same initialisation and same points: after 5 steps only float32 round-off separates them
    assert acc_hist[-1]["loss"] == pytest.approx(cpu_hist[-1]["loss"], rel=1e-3)
    m = diagnostics.all_metrics(acc_model, device=ACCELERATOR)
    ref = diagnostics.all_metrics(cpu_model)
    assert m["accuracy"]["relative_l2_u"] == pytest.approx(ref["accuracy"]["relative_l2_u"], rel=1e-3)


# --- diagnostics -------------------------------------------------------------

def test_first_derivative_does_not_need_create_graph():
    """`_ddx` no longer builds the derivative graph: the values are bitwise the same."""
    torch.manual_seed(0)
    model = PINN()
    x, t = torch.rand(300, 1), torch.rand(300, 1) * T
    xg = x.clone().requires_grad_(True)
    with_graph = torch.autograd.grad(model(xg, t).sum(), xg, create_graph=True)[0]
    u, ux = diagnostics._ddx(model, x, t)
    assert torch.equal(ux, with_graph.detach())
    assert not ux.requires_grad


# --- checkpoints -------------------------------------------------------------

def test_checkpoint_is_cpu_portable(tmp_path):
    dev = ACCELERATOR or "cpu"
    model = pinn.train(n_epochs=2, seed=1, verbose=False, device=dev)
    path = tmp_path / "m.pt"
    pinn.save_checkpoint(model, path)
    stored = torch.load(path, weights_only=True)  # no map_location: tensors must already be CPU
    assert all(v.device.type == "cpu" for v in stored.values())
    loaded = pinn.load_checkpoint(path)
    assert all(p.device.type == "cpu" for p in loaded.parameters())
    assert all(torch.equal(p.detach().cpu(), q) for p, q in zip(model.parameters(), loaded.parameters()))
    x, t = torch.rand(50, 1), torch.rand(50, 1) * T
    with torch.no_grad():
        assert torch.allclose(model(x.to(dev), t.to(dev)).cpu(), loaded(x, t), atol=1e-5)
    assert diagnostics.all_metrics(loaded)["accuracy"]["relative_l2_u"] > 0


def test_every_checkpoint_load_names_a_map_location():
    for f in ("pinn.py", "plot_ab.py", "run_ab.py", "smoke.py", "diagnostics.py"):
        for line in (REPO / f).read_text().splitlines():
            if "torch.load(" in line:
                assert "map_location" in line, f"{f}: {line.strip()}"


# --- output protection -------------------------------------------------------

def test_run_id_names_time_device_and_commit():
    rid = runlib.new_run_id(torch.device("cpu"))
    stamp, dev, sha = rid.split("_")
    assert len(stamp) == 16 and stamp.endswith("Z") and dev == "cpu" and sha


def test_run_directory_refuses_to_be_overwritten(tmp_path):
    first = runlib.make_run_dir("cpu", tmp_path, "run1")
    assert first.is_dir()
    with pytest.raises(FileExistsError):
        runlib.make_run_dir("cpu", tmp_path, "run1")
    assert runlib.make_run_dir("cpu", tmp_path, "run1", overwrite=True) == first
    with pytest.raises(ValueError):
        runlib.make_run_dir("cpu", tmp_path, "../escape")


def test_existing_file_needs_explicit_overwrite(tmp_path):
    f = tmp_path / "x.json"
    runlib.write_json(f, {"a": 1})
    with pytest.raises(FileExistsError):
        runlib.write_json(f, {"a": 2})
    assert json.loads(f.read_text()) == {"a": 1}
    runlib.write_json(f, {"a": 2}, overwrite=True)
    assert json.loads(f.read_text()) == {"a": 2}


@pytest.mark.parametrize("rel", sorted(HISTORICAL_SHA256))
def test_historical_outputs_cannot_be_overwritten(rel):
    assert rel in runlib.HISTORICAL
    for overwrite in (False, True):
        with pytest.raises(PermissionError):
            runlib.safe_output_path(REPO / rel, overwrite=overwrite)
    assert runlib.sha256(REPO / rel) == HISTORICAL_SHA256[rel]


def test_other_tracked_files_cannot_be_overwritten():
    with pytest.raises(PermissionError):
        runlib.safe_output_path(REPO / "README.md", overwrite=True)
    with pytest.raises(PermissionError):  # the results directory itself is not a run directory
        runlib.make_run_dir("cpu", REPO, "results", overwrite=True)


def test_command_lines_refuse_the_historical_figures(monkeypatch):
    monkeypatch.chdir(REPO)
    with pytest.raises(PermissionError):
        pinn.main(["--bc", "value", "--epochs", "1", "--out", "pinn_result.png", "--overwrite"])
    with pytest.raises(PermissionError):
        plot_ab.main(["--run-dir", "results", "--out-dir", "results", "--overwrite"])
    for rel, digest in HISTORICAL_SHA256.items():
        assert runlib.sha256(REPO / rel) == digest


def test_old_output_arguments_are_gone():
    """The former --out/--work-dir of run_ab.py could target the tracked results."""
    for old in (["--out", "results/ab_results.json"], ["--work-dir", "runs"]):
        with pytest.raises(SystemExit):
            run_ab.main(["--epochs", "1", *old])


def test_default_outputs_go_to_a_new_run_directory(tmp_path):
    out = pinn.main(["--bc", "value", "--epochs", "2", "--results-root", str(tmp_path)])
    assert out.name == "pinn_result.png" and out.parent.parent == tmp_path
    stamp, dev, sha = out.parent.name.split("_")
    assert dev == "cpu"
    assert {p.name for p in out.parent.iterdir()} == {"pinn_result.png", "model.pt", "run.json"}
    run = json.loads((out.parent / "run.json").read_text())
    assert run["provenance"]["resolved_device"] == "cpu" and run["config"]["bc"] == "value"


# --- no cache: a result always comes from the run that reports it -------------

def test_run_ab_writes_an_isolated_run_and_refuses_to_repeat_it(tmp_path):
    run_dir = _ab(tmp_path, "--epochs", "2")
    assert run_dir == tmp_path / "r"
    assert {p.name for p in run_dir.iterdir()} == {"ab_results.json", "ab_results.csv", "runs",
                                                   "checkpoints"}
    with pytest.raises(FileExistsError):
        _ab(tmp_path, "--epochs", "2")


def test_stale_records_are_never_reused(tmp_path):
    run_dir = _ab(tmp_path, "--epochs", "2")
    first = json.loads((run_dir / "ab_results.json").read_text())["runs"][0]
    assert first["epochs"] == 2 and first["device"] == "cpu" and first["final_batch"]["epoch"] == 1

    # Plant a record that claims another device and another budget with a perfect error.
    record = run_dir / "runs" / "A_seed0.json"
    fake = dict(first, device="cuda", epochs=15000)
    fake["metrics"] = json.loads(json.dumps(first["metrics"]))
    fake["metrics"]["accuracy"]["relative_l2_u"] = 0.0
    record.write_text(json.dumps(fake))

    run_dir = _ab(tmp_path, "--epochs", "3", "--overwrite")
    results = json.loads((run_dir / "ab_results.json").read_text())
    second = results["runs"][0]
    assert second["epochs"] == 3 and second["final_batch"]["epoch"] == 2  # really retrained
    assert second["device"] == "cpu" and results["config"]["resolved_device"] == "cpu"
    assert second["metrics"]["accuracy"]["relative_l2_u"] > 0
    assert json.loads(record.read_text())["epochs"] == 3
    assert "record.exists" not in (REPO / "run_ab.py").read_text()


def test_plot_ab_reads_a_run_directory_and_writes_inside_it(tmp_path):
    run_dir = run_ab.main(["--seeds", "0", "--epochs", "2", "--results-root", str(tmp_path),
                           "--run-id", "r"])
    figures = plot_ab.main(["--run-dir", str(run_dir)])
    assert figures == run_dir / "figures"
    assert {p.name for p in figures.iterdir()} == {"periodicity_mismatch.png", "ab_seeds.png",
                                                   "pinn_result_value_derivative.png"}
    with pytest.raises(FileExistsError):
        plot_ab.main(["--run-dir", str(run_dir)])


# --- provenance --------------------------------------------------------------

def test_provenance_separates_requested_and_resolved_device(monkeypatch, tmp_path):
    _no_accelerators(monkeypatch)
    resolved = resolve_device("auto")
    prov = runlib.provenance("auto", resolved)
    assert prov["requested_device"] == "auto" and prov["resolved_device"] == "cpu"
    for key in ("python", "torch", "numpy", "platform", "cuda_version", "cudnn_version", "gpu_name",
                "git_head", "git_dirty", "source_sha256", "created_utc"):
        assert key in prov
    assert prov["gpu_name"] is None and len(prov["git_head"]) == 40

    run_dir = run_ab.main(["--seeds", "0", "--formulations", "A", "--epochs", "2", "--device", "auto",
                           "--results-root", str(tmp_path)])
    results = json.loads((run_dir / "ab_results.json").read_text())
    assert results["environment"]["requested_device"] == "auto"
    assert results["environment"]["resolved_device"] == "cpu"
    assert "_cpu_" in run_dir.name
    run = results["runs"][0]
    assert set(run["timing"]) == {"train_wall_s", "optimization_step", "evaluation_s", "inference"}
    assert set(run["memory"]) == {"training", "evaluation"}
    assert run["timing"]["inference"]["points"] == 300 * 150


# --- smoke script ------------------------------------------------------------

def test_smoke_runs_on_cpu_and_refuses_long_runs(tmp_path):
    summary = smoke.main(["--epochs", "3", "--results-root", str(tmp_path), "--run-id", "s"])
    assert summary["provenance"]["resolved_device"] == "cpu"
    failed = [c["name"] for c in summary["checks"] if not c["passed"]]
    assert failed in ([], ["A: training loss decreases"], ["B: training loss decreases"],
                      ["A: training loss decreases", "B: training loss decreases"])
    assert (tmp_path / "s" / "smoke_summary.json").exists()
    with pytest.raises(SystemExit):
        smoke.main(["--epochs", "15000", "--results-root", str(tmp_path)])

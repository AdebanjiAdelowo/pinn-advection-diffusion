"""Tests for the remote launchers colab/run_cuda.ipynb and kaggle/run_cuda.ipynb.

The notebooks are launchers around the repository scripts. These tests check
their structure, their gates, the pinned checkout, the stable run identity and
that both platforms request the same experiment. No GPU is needed: launcher
cells are executed against temporary directories and a CPU smoke summary.
"""

import ast
import copy
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import runs as runlib
import smoke

NOTEBOOKS = {"colab": REPO / "colab" / "run_cuda.ipynb", "kaggle": REPO / "kaggle" / "run_cuda.ipynb"}
SHA = re.compile(r"[0-9a-f]{40}")
PLATFORM_FLAGS = ("--results-root", "--run-id", "--note")  # paths and free text, not the experiment


def load(platform: str) -> dict:
    return json.loads(NOTEBOOKS[platform].read_text())


def code_cells(platform: str) -> list[str]:
    return ["".join(c["source"]) for c in load(platform)["cells"] if c["cell_type"] == "code"]


def kaggle_cell(tag: str, tmp_path=None) -> str:
    """The Kaggle code cell that starts with `# [tag]`, with /kaggle/working moved to tmp_path."""
    found = [s for s in code_cells("kaggle") if s.startswith(f"# [{tag}]")]
    assert len(found) == 1, tag
    return found[0] if tmp_path is None else found[0].replace("/kaggle/working", str(tmp_path))


def gate_index(platform: str) -> int:
    """Colab halts with an exception; Kaggle finishes normally and its gate cell is tagged."""
    marker = "raise StopNotebook" if platform == "colab" else "# [gate]"
    found = [i for i, s in enumerate(code_cells(platform)) if marker in s]
    assert len(found) == 1
    return found[0]


def kaggle_full_cells() -> list[str]:
    return code_cells("kaggle")[gate_index("kaggle") + 1:]


def kaggle_config(tmp_path, **overrides) -> dict:
    src = kaggle_cell("config", tmp_path)
    for name, value in overrides.items():
        src, n = re.subn(rf"^{name} = .*$", f"{name} = {value!r}", src, flags=re.M)
        assert n == 1, name
    ns = {}
    exec(src, ns)
    return ns


def main_calls(platform: str, namespace: dict) -> list[tuple[str, list[str]]]:
    """Every `<module>.main([...])` call of a notebook, with its argument list evaluated."""
    calls = []
    for src in code_cells(platform):
        for node in ast.walk(ast.parse(src)):
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "main" and isinstance(node.func.value, ast.Name)):
                args = eval(compile(ast.Expression(node.args[0]), "<cell>", "eval"), dict(namespace))
                calls.append((node.func.value.id, args))
    return calls


def experiment(args: list[str]) -> list[str]:
    """Argument list without the platform-specific flags and their values."""
    out, skip = [], False
    for a in args:
        if skip:
            skip = False
        elif a in PLATFORM_FLAGS:
            skip = True
        else:
            out.append(a)
    return out


# --- structure ---------------------------------------------------------------

@pytest.mark.parametrize("platform", NOTEBOOKS)
def test_notebook_is_valid_nbformat(platform):
    nbformat = pytest.importorskip("nbformat")
    nbformat.validate(nbformat.read(NOTEBOOKS[platform], as_version=4))


@pytest.mark.parametrize("platform", NOTEBOOKS)
def test_every_code_cell_parses(platform):
    cells = code_cells(platform)
    assert len(cells) >= 10
    for src in cells:
        ast.parse(src)


@pytest.mark.parametrize("platform", NOTEBOOKS)
def test_no_stored_outputs(platform):
    for c in load(platform)["cells"]:
        if c["cell_type"] == "code":
            assert c["outputs"] == [] and c["execution_count"] is None


@pytest.mark.parametrize("platform", NOTEBOOKS)
def test_run_full_is_false_by_default_and_smoke_is_200_iterations(platform):
    src = code_cells(platform)[0]
    assert re.search(r"^RUN_FULL = False\b", src, flags=re.M)
    assert re.search(r"^SMOKE_ITERATIONS = 200$", src, flags=re.M)
    assigned = sum(len(re.findall(r"^\s*RUN_FULL\s*=[^=]", s, flags=re.M)) for s in code_cells(platform))
    assert assigned == 1, "RUN_FULL is set in one place only"


def test_ref_is_pinned():
    kaggle_ref = re.search(r'^REF = "([^"]*)"', code_cells("kaggle")[0], flags=re.M).group(1)
    assert SHA.fullmatch(kaggle_ref), "the Kaggle REF must be a full commit SHA"
    colab_ref = re.search(r'^REF = "([^"]*)"', code_cells("colab")[0], flags=re.M).group(1)
    assert SHA.fullmatch(colab_ref) or colab_ref.startswith("REPLACE_WITH_")
    for platform in NOTEBOOKS:  # a branch or tag name is refused before anything is cloned
        assert 're.fullmatch(r"[0-9a-f]{40}", REF)' in "\n".join(code_cells(platform)[:3])


# --- gates: Colab (approved behaviour: a deliberate exception) -------------------

def test_colab_gate_prints_and_halts_unless_run_full(capsys):
    gate = code_cells("colab")[gate_index("colab")]
    with pytest.raises(Exception) as err:
        exec(gate, {"RUN_FULL": False})
    assert type(err.value).__name__ == "StopNotebook"
    assert capsys.readouterr().out.strip() == "CUDA SMOKE COMPLETE. No full historical experiment was run."
    exec(gate, {"RUN_FULL": True})
    assert capsys.readouterr().out == ""


def test_colab_full_experiment_cells_are_gated_on_their_own():
    later = code_cells("colab")[gate_index("colab") + 1:]
    assert len(later) == 5
    for src in later:
        with pytest.raises(AssertionError, match="gated"):
            exec(src, {"RUN_FULL": False})


@pytest.mark.parametrize("platform", NOTEBOOKS)
def test_nothing_expensive_before_the_gate(platform):
    for src in code_cells(platform)[:gate_index(platform) + 1]:
        assert '"--epochs", "15000"' not in src and "run_ab" not in src


# --- gates: Kaggle (the smoke run finishes successfully) --------------------------

NOT_TRUE = [False, 0, 1, "True", "yes", None]
SMOKE_COMPLETE = "KAGGLE CUDA SMOKE COMPLETE. No full experiment was run."


@pytest.fixture
def no_experiments(monkeypatch):
    """Any attempt to start a run through the repository scripts fails the test."""
    import plot_ab
    import run_ab

    def forbidden(*args, **kwargs):
        raise RuntimeError("an experiment was started")

    for module in (smoke, run_ab, plot_ab):
        monkeypatch.setattr(module, "main", forbidden)


def test_kaggle_cells_are_in_the_required_order():
    tags = [re.match(r"# \[([a-z-]+)\]", s).group(1) for s in code_cells("kaggle")]
    assert tags == ["config", "environment", "checkout", "dependencies", "integrity", "tests", "smoke",
                    "helpers", "validate", "summary", "package", "gate",
                    "full-cuda", "full-cpu", "full-compare", "full-figures", "full-package"]
    package = kaggle_cell("package")
    assert package.rstrip().endswith("package()"), "the smoke run is packaged before the gate"
    assert tags.index("package") < tags.index("gate") < tags.index("full-cuda")


@pytest.mark.parametrize("value", NOT_TRUE)
def test_kaggle_smoke_run_finishes_without_an_exception(value, capsys, no_experiments):
    """The gate and every later cell run to the end, and no experiment starts."""
    ns = {"RUN_FULL": value}
    for src in code_cells("kaggle")[gate_index("kaggle"):]:
        exec(src, ns)
    out = capsys.readouterr().out.splitlines()
    assert out[0] == SMOKE_COMPLETE
    assert len(out) == 6 and all(line.startswith("Skipped: the full experiment runs only with") for line in out[1:])
    assert set(ns) - {"__builtins__"} == {"RUN_FULL"}, "a gated cell executed part of its body"


def test_kaggle_gate_is_silent_when_run_full_is_true(capsys):
    exec(code_cells("kaggle")[gate_index("kaggle")], {"RUN_FULL": True})
    assert capsys.readouterr().out == ""


def test_kaggle_notebook_never_raises_on_purpose():
    for src in code_cells("kaggle"):
        tree = ast.parse(src)
        assert not any(isinstance(n, ast.Raise) for n in ast.walk(tree))
        assert "StopNotebook" not in src and "SystemExit" not in src and "sys.exit" not in src
    for src in code_cells("kaggle")[gate_index("kaggle"):]:
        assert not any(isinstance(n, ast.Assert) and "RUN_FULL" in ast.unparse(n.test)
                       for n in ast.walk(ast.parse(src)))


def test_every_kaggle_full_cell_is_wholly_under_run_full_is_true():
    cells = kaggle_full_cells()
    assert len(cells) == 5
    for src in cells:
        body = ast.parse(src).body
        assert len(body) == 1 and isinstance(body[0], ast.If), "the whole cell must be one gated block"
        gate = body[0]
        assert ast.unparse(gate.test) == "RUN_FULL is not True"
        assert len(gate.body) == 1 and ast.unparse(gate.body[0]).startswith("print(")
        assert gate.orelse, "the experiment code lives in the else branch"
    assert '"--epochs", "15000"' in cells[0] and '"--epochs", "15000"' in cells[1]


def test_kaggle_full_cells_open_only_for_exactly_true(tmp_path, monkeypatch, capsys):
    import run_ab

    started = []
    monkeypatch.setattr(run_ab, "main", lambda args: started.append(args) or tmp_path)
    cuda_cell, cpu_cell = kaggle_full_cells()[:2]
    for value in NOT_TRUE:
        ns = {"RUN_FULL": value, "RUN_DIR": tmp_path}
        exec(cuda_cell, ns)
        exec(cpu_cell, ns)
    assert started == []

    ns = {"RUN_FULL": True, "RUN_DIR": tmp_path}
    exec(cuda_cell, ns)
    exec(cpu_cell, ns)
    assert [experiment(a) for a in started] == [
        ["--device", "cuda", "--seeds", "42", "0", "1", "2", "3", "--epochs", "15000",
         "--formulations", "A", "B"],
        ["--device", "cpu", "--seeds", "42", "--epochs", "15000", "--formulations", "A"]]
    out = capsys.readouterr().out
    assert out.count("Skipped") == 2 * len(NOT_TRUE), "only the refused executions print the skip line"


def test_kaggle_provenance_records_requested_ref_and_resolved_head():
    package = kaggle_cell("package")
    for field in ("requested_ref=REF", "resolved_head=HEAD", "head_equals_ref=HEAD == REF", "tree_clean="):
        assert field in package
    checkout = kaggle_cell("checkout")
    assert 'assert HEAD == REF' in checkout and 'git("status", "--porcelain") == ""' in checkout
    assert "assert_historical_unchanged()" in package


# --- same experiment on both platforms ----------------------------------------

def test_colab_and_kaggle_request_the_same_experiment(tmp_path):
    (tmp_path / "pinn-advection-diffusion-runs").mkdir()
    colab_ns = {}
    exec(code_cells("colab")[0], colab_ns)
    kaggle_ns = kaggle_config(tmp_path)
    for ns in (colab_ns, kaggle_ns):
        ns.update(CUDA_RUN=Path("CUDA_RUN"), SMOKE_ID="smoke_01")
    colab = [(m, experiment(a)) for m, a in main_calls("colab", colab_ns)]
    kaggle = [(m, experiment(a)) for m, a in main_calls("kaggle", kaggle_ns)]
    assert colab == kaggle
    assert colab == [
        ("smoke", ["--device", "cuda", "--epochs", "200"]),
        ("run_ab", ["--device", "cuda", "--seeds", "42", "0", "1", "2", "3", "--epochs", "15000",
                    "--formulations", "A", "B"]),
        ("run_ab", ["--device", "cpu", "--seeds", "42", "--epochs", "15000", "--formulations", "A"]),
        ("plot_ab", ["--run-dir", "CUDA_RUN", "--device", "cuda"]),
    ]
    assert colab_ns["REPO_URL"] == kaggle_ns["REPO_URL"]


def test_kaggle_notebook_contains_no_pinn_implementation():
    source = "\n".join(code_cells("kaggle"))
    for forbidden in ("nn.Module", "nn.Linear", "torch.optim", "autograd.grad", ".backward(", "torch.rand(",
                      "torch.manual_seed", "def train", "def pde_residual", "def u_exact", "StepLR",
                      "torch.sin", "import pinn", "import diagnostics"):
        assert forbidden not in source, forbidden
    classes = [n.name for s in code_cells("kaggle") for n in ast.walk(ast.parse(s))
               if isinstance(n, ast.ClassDef)]
    assert classes == []
    for used in ("smoke.main(", "run_ab.main(", "plot_ab.main("):
        assert used in source


# --- Kaggle: stable run identity and isolated outputs --------------------------

def test_kaggle_run_id_is_stable(tmp_path):
    first = kaggle_config(tmp_path)
    assert re.fullmatch(r"kaggle_\d{8}T\d{6}Z_cuda_[0-9a-f]{7}", first["RUN_ID"])
    assert first["RUN_ID"].endswith(first["REF"][:7])
    stored = (tmp_path / "pinn-advection-diffusion-runs" / "CURRENT_RUN_ID").read_text()

    again = dict(first)
    exec(kaggle_cell("config", tmp_path), again)            # the cell is run a second time
    restarted = kaggle_config(tmp_path)                      # a fresh kernel
    full = kaggle_config(tmp_path, RUN_FULL=True)            # RUN_FULL switched on
    for ns in (again, restarted, full):
        assert ns["RUN_ID"] == first["RUN_ID"] and ns["RUN_DIR"] == first["RUN_DIR"]
        assert ns["ARCHIVE"] == first["ARCHIVE"]
    assert full["RUN_FULL"] is True and first["RUN_FULL"] is False
    assert (tmp_path / "pinn-advection-diffusion-runs" / "CURRENT_RUN_ID").read_text() == stored


def test_kaggle_run_id_is_not_reused_for_another_ref(tmp_path):
    kaggle_config(tmp_path)
    with pytest.raises(AssertionError, match="belongs to REF"):
        kaggle_config(tmp_path, REF="1" * 40)


def test_kaggle_config_needs_the_kaggle_working_directory(tmp_path):
    with pytest.raises(AssertionError, match="meant for Kaggle"):
        kaggle_config(tmp_path / "missing")


def test_kaggle_outputs_are_isolated_from_the_repository(tmp_path):
    ns = kaggle_config(tmp_path)
    work, runs_root, run_dir, archive = ns["WORK"], ns["RUNS_ROOT"], ns["RUN_DIR"], ns["ARCHIVE"]
    assert work == tmp_path / "pinn-advection-diffusion"
    assert run_dir == runs_root / ns["RUN_ID"] and run_dir.is_dir()
    assert archive == tmp_path / f"pinn-advection-diffusion-{ns['RUN_ID']}.zip"
    for p in (runs_root, run_dir, archive):
        assert work not in p.parents and p != work

    ns.update(CUDA_RUN=run_dir / "full_cuda", SMOKE_ID="smoke_01")
    calls = main_calls("kaggle", ns)
    for module, args in calls:
        assert "--overwrite" not in args
        if module in ("smoke", "run_ab"):
            assert args[args.index("--results-root") + 1] == str(run_dir)
        else:
            assert Path(args[args.index("--run-dir") + 1]).parent == run_dir
    assert [a[a.index("--run-id") + 1] for m, a in calls if m != "plot_ab"] == [
        "smoke_01", "full_cuda", "cpu_reference"]

    source = "\n".join(code_cells("kaggle"))
    assert "--overwrite" not in source and "overwrite=True" not in source
    for rel in runlib.HISTORICAL:  # the historical files are only ever read
        assert f'"{rel}"' not in source and f"'{rel}'" not in source
    assert "assert_historical_unchanged()" in kaggle_cell("package")


# --- Kaggle: pinned checkout ---------------------------------------------------

def _checkout(tmp_path, ref, work=None):
    ns = dict(REPO_URL=str(REPO), REF=ref, WORK=work or tmp_path / "clone", subprocess=subprocess,
              re=re, os=_NoChdir(), sys=_NoPath())
    exec(kaggle_cell("checkout"), ns)
    return ns


class _NoChdir:
    def chdir(self, path):
        pass


class _NoPath:
    path = []


@pytest.fixture(scope="module")
def head():
    out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True)
    if out.returncode != 0:
        pytest.skip("not a git checkout")
    return out.stdout.strip()


def test_kaggle_checkout_pins_the_commit(tmp_path, head):
    ns = _checkout(tmp_path, head)
    assert ns["HEAD"] == head and ns["SUBJECT"]
    work = tmp_path / "clone"
    assert subprocess.run(["git", "rev-parse", "HEAD"], cwd=work, capture_output=True,
                          text=True).stdout.strip() == head
    _checkout(tmp_path, head)  # running the cell again on the existing clone is fine


def test_kaggle_checkout_refuses_an_unknown_commit(tmp_path, head):
    with pytest.raises(subprocess.CalledProcessError):
        _checkout(tmp_path, "0" * 40)


def test_kaggle_checkout_refuses_a_branch_name(tmp_path, head):
    _checkout(tmp_path, head)
    subprocess.run(["git", "branch", "moving", head], cwd=tmp_path / "clone", check=True)
    with pytest.raises(AssertionError, match="full 40-character commit SHA"):
        _checkout(tmp_path, "moving")


def test_kaggle_checkout_refuses_a_modified_tree(tmp_path, head):
    _checkout(tmp_path, head)
    (tmp_path / "clone" / "pinn.py").write_text("# modified\n")
    with pytest.raises((AssertionError, subprocess.CalledProcessError)):
        _checkout(tmp_path, head)


# --- Kaggle: smoke validation, summary and projection --------------------------

@pytest.fixture(scope="module")
def helpers():
    ns = {"Path": Path}
    exec(kaggle_cell("helpers"), ns)
    return ns


@pytest.fixture(scope="module")
def cuda_like_summary(cpu_smoke):
    """A real 200-iteration CPU smoke summary, relabelled as if it came from CUDA."""
    summary, smoke_dir = cpu_smoke
    assert summary["passed"]
    summary = copy.deepcopy(summary)
    summary["provenance"].update(requested_device="cuda", resolved_device="cuda", gpu_name="Test GPU")
    for c in summary["checks"]:
        c["name"] = c["name"].replace("every parameter is on cpu", "every parameter is on cuda")
    for run in summary["runs"].values():
        for phase in ("training", "evaluation"):
            run["memory"][phase] = dict(backend="cuda", peak_allocated_bytes=3 << 20,
                                        peak_reserved_bytes=22 << 20)
    return summary, smoke_dir


def test_launcher_uses_check_names_that_smoke_py_produces(helpers, cuda_like_summary):
    summary, _ = cuda_like_summary
    for key in ("EXACT_CHECK", "RESIDUAL_CHECK", "BATCH_CHECK", "LEAF_CHECK"):
        assert helpers["check_of"](summary, helpers[key])["passed"]
    with pytest.raises(AssertionError, match="smoke check not found"):
        helpers["check_of"](summary, "no such check")


def test_validate_smoke_accepts_a_complete_cuda_summary(helpers, cuda_like_summary):
    summary, smoke_dir = cuda_like_summary
    helpers["validate_smoke"](summary, 200, smoke_dir)


@pytest.mark.parametrize("mutate, match", [
    (lambda s: s["provenance"].update(resolved_device="cpu"), "not CUDA"),
    (lambda s: s["provenance"].update(requested_device="auto"), "not cuda"),
    (lambda s: s["checks"][0].update(passed=False), "smoke checks failed"),
    (lambda s: [c.update(passed=False) for c in s["checks"]
                if c["name"] == "B: loss decreases on the fixed validation batch"], "smoke checks failed"),
    (lambda s: s["runs"]["B"].pop("fixed_batch_final_loss"), "predates the fixed-batch smoke validation"),
    (lambda s: s["runs"]["A"].update(fixed_batch_final_loss=float("inf")), "not finite"),
    (lambda s: s["runs"]["B"].update(fixed_batch_final_loss=s["runs"]["B"]["fixed_batch_initial_loss"]),
     "did not decrease"),
    (lambda s: s["runs"].pop("B"), "formulations A and B"),
    (lambda s: s["runs"]["A"]["history"][-1].update(epoch=150), "did not complete"),
    (lambda s: s["runs"]["B"]["history"][-1].update(loss=float("nan")), "not finite"),
    (lambda s: s["runs"]["A"]["timing"]["optimization_step"].update(median_step_s=None), "timing"),
    (lambda s: s["runs"]["B"]["memory"]["training"].update(backend="cpu"), "not measured on CUDA"),
    (lambda s: s["runs"]["A"]["memory"]["evaluation"].update(peak_allocated_bytes=0), "implausible"),
])
def test_validate_smoke_rejects_an_incomplete_summary(helpers, cuda_like_summary, mutate, match):
    summary, smoke_dir = cuda_like_summary
    broken = copy.deepcopy(summary)
    mutate(broken)
    with pytest.raises(AssertionError, match=match):
        helpers["validate_smoke"](broken, 200, smoke_dir)


def test_validate_smoke_needs_the_checkpoints_and_the_iteration_count(helpers, cuda_like_summary, tmp_path):
    summary, smoke_dir = cuda_like_summary
    with pytest.raises(AssertionError, match="checkpoint"):
        helpers["validate_smoke"](summary, 200, tmp_path)
    with pytest.raises(AssertionError, match="did not complete"):
        helpers["validate_smoke"](summary, 201, smoke_dir)


def test_smoke_table_and_projection(helpers, cuda_like_summary):
    summary, _ = cuda_like_summary
    rows = helpers["smoke_rows"](summary, "Kaggle", "Test GPU", "a" * 40, "a" * 40, "kaggle_x")
    assert list(rows) == ["A", "B"]
    for name, row in rows.items():
        assert row["platform"] == "Kaggle" and row["GPU"] == "Test GPU" and row["formulation"] == name
        assert row["git REF"] == row["git HEAD"] == "a" * 40 and row["RUN_ID"] == "kaggle_x"
        assert row["iterations"] == 200 and row["checkpoint loads and evaluates on CPU"] is True
        run = summary["runs"][name]
        assert row["fixed-batch loss, untrained"] == run["fixed_batch_initial_loss"]
        assert row["fixed-batch loss, after training"] == run["fixed_batch_final_loss"]
        assert row["fixed-batch loss, after training"] < row["fixed-batch loss, untrained"]
        assert row["training batch loss, last iteration"] == run["history"][-1]["loss"]
        assert row["CUDA peak allocated, training [MiB]"] == 3.0
        assert row["CUDA peak reserved, evaluation [MiB]"] == 22.0
        assert row["analytical residual, max abs"] < 1e-10
        assert row["CUDA vs CPU residual, max abs diff"] < 1e-5
        assert all(v is not None for v in row.values())
    table = helpers["format_table"](rows)
    assert len(table.splitlines()) == len(rows["A"]) and "Kaggle" in table

    proj = helpers["project_full_runtime"](rows)
    assert proj["label"] == "Projected from the 200-iteration smoke; not a benchmark or guarantee."
    step = {n: summary["runs"][n]["timing"]["optimization_step"]["median_step_s"] for n in rows}
    assert proj["per_run_s"]["A"] == pytest.approx(step["A"] * 15000)
    assert proj["cuda_training_total_s"] == pytest.approx(5 * 15000 * (step["A"] + step["B"]))
    assert "print(PROJECTION[\"label\"])" in kaggle_cell("summary")

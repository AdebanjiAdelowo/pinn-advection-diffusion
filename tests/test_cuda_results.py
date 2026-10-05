"""Tests for the curated CUDA evidence in cuda_results/.

They check that the evidence files are the ones recorded in the manifest, that
summary.json is what the script recomputes from them, and that the tables of
REMOTE_GPU.md are exactly the recomputed ones. Nothing here needs a GPU.
"""

import hashlib
import json
import re
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
EVIDENCE = REPO / "cuda_results"
sys.path.insert(0, str(EVIDENCE))

import summarize

COMMIT = "00f43dc76da5c08e41d46c572ea21f7736726c9e"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def evidence_files() -> list[str]:
    return sorted(p.relative_to(EVIDENCE).as_posix() for p in EVIDENCE.rglob("*")
                  if p.is_file() and "__pycache__" not in p.parts)


@pytest.fixture(scope="module")
def summary() -> dict:
    return json.loads((EVIDENCE / "summary.json").read_text())


@pytest.fixture(scope="module")
def recomputed() -> dict:
    return json.loads(json.dumps(summarize._jsonable(summarize.build())))


def _assert_same(a, b, where="summary"):
    if isinstance(a, dict):
        assert isinstance(b, dict) and a.keys() == b.keys(), where
        for k in a:
            _assert_same(a[k], b[k], f"{where}.{k}")
    elif isinstance(a, list):
        assert isinstance(b, list) and len(a) == len(b), where
        for i, (x, y) in enumerate(zip(a, b)):
            _assert_same(x, y, f"{where}[{i}]")
    elif isinstance(a, float) and not isinstance(a, bool):
        assert b == pytest.approx(a, rel=1e-12, abs=0), where
    else:
        assert a == b, where


# --- manifest ----------------------------------------------------------------

def test_manifest_lists_every_file_with_its_hash():
    lines = [l for l in (EVIDENCE / "MANIFEST.sha256").read_text().splitlines() if l and not l.startswith("#")]
    recorded = {name: digest for digest, name in (l.split("  ", 1) for l in lines)}
    assert sorted(recorded) == [f for f in evidence_files() if f != "MANIFEST.sha256"]
    for name, digest in recorded.items():
        assert sha256(EVIDENCE / name) == digest, name


def test_manifest_maps_every_file_to_a_source():
    manifest = json.loads((EVIDENCE / "MANIFEST.json").read_text())
    assert sorted(manifest["files"]) == [f for f in evidence_files() if not f.startswith("MANIFEST.")]
    for name, entry in manifest["files"].items():
        assert entry["sha256"] == sha256(EVIDENCE / name), name
        assert entry["kind"] and entry["source"], name
    sources = manifest["source_archives"]
    assert len(sources) == 6 and all(re.fullmatch(r"[0-9a-f]{64}", s["sha256"]) for s in sources.values())
    comments = (EVIDENCE / "MANIFEST.sha256").read_text()
    readme = (EVIDENCE / "README.md").read_text()
    for s in sources.values():   # the archive hashes are stated in all three places
        assert s["sha256"] in comments and s["sha256"] in readme


def test_no_checkpoints_archives_or_large_files_are_committed():
    files = [EVIDENCE / f for f in evidence_files()]
    assert not [f for f in files if f.suffix in (".pt", ".zip", ".png", ".ipynb", ".npy", ".npz")]
    assert max(f.stat().st_size for f in files) < 200_000
    assert sum(f.stat().st_size for f in files) < 1_000_000


# --- the reference run -------------------------------------------------------

def test_reference_run_is_the_committed_experiment_on_a_tesla_t4(summary):
    p = summary["provenance"]
    assert p["commit"] == COMMIT == p["requested_ref"] and p["head_equals_ref"] and p["tree_clean"]
    assert p["gpu"] == "Tesla T4" and p["resolved_device"] == "cuda"
    assert p["configuration"]["formulations"] == ["A", "B"] and p["configuration"]["seeds"] == [42, 0, 1, 2, 3]
    assert p["configuration"]["epochs"] == 15000 and p["runs"] == 10
    assert p["every_run_on_cuda_with_15000_iterations"] and p["configuration_equals_cpu_historical"]
    assert p["smoke_before_full"]["smoke_passed"] and p["smoke_before_full"]["smoke_then_cuda_runs_then_cpu_reference"]
    ref = p["cpu_reference"]
    assert (ref["device"], ref["seeds"], ref["formulations"], ref["epochs"]) == ("cpu", [42], ["A"], 15000)
    assert ref["commit"] == COMMIT and ref["same_platform_string"] and ref["torch_threads"] == 2


def test_summary_json_is_what_the_script_recomputes(summary, recomputed):
    _assert_same(summary, recomputed)


def test_cpu_column_is_the_committed_cpu_result(summary):
    committed = json.loads((REPO / "results" / "ab_results.json").read_text())["summary"]
    for name in ("A", "B"):
        cpu = summary["five_seed"][name]
        assert cpu["relative_l2_u"]["cpu_historical"]["mean"] == pytest.approx(committed[name]["rel_l2_u"]["mean"], rel=1e-12)
        assert cpu["relative_l2_u"]["cpu_historical"]["std"] == pytest.approx(committed[name]["rel_l2_u"]["std"], rel=1e-12)
        assert cpu["derivative_mismatch_rms"]["cpu_historical"]["mean"] == pytest.approx(committed[name]["deriv_per_rms"]["mean"], rel=1e-12)
        assert cpu["pde_residual_rms"]["cpu_historical"]["mean"] == pytest.approx(committed[name]["pde_res_rms"]["mean"], rel=1e-12)


def test_scientific_conclusions_hold_on_cuda(summary):
    fs, c = summary["five_seed"], summary["conclusions"]
    assert c["cuda_A_over_B_derivative_mismatch"] > 10          # B reduces the derivative mismatch
    assert c["cuda_B_over_A_pde_residual"] > 2                  # B has the higher PDE residual
    lower, higher = c["cuda_seeds_where_B_has_lower_relative_l2_than_A"], c["cuda_seeds_where_B_has_higher_relative_l2_than_A"]
    assert lower and higher, "B is not uniformly better or worse than A in relative L2"
    for name in ("A", "B"):                                     # no device effect beyond the seed variation
        for metric, entry in fs[name].items():
            d = entry["paired_difference_cuda_minus_cpu"]
            assert abs(d["mean"]) < d["std"], (name, metric)


# --- reproducibility ---------------------------------------------------------

def test_exact_equality_claims_rest_on_tensors_histories_and_diagnostics(summary):
    rp = summary["reproducibility"]
    for name in ("A", "B"):
        d = rp["seed42_diagnostic"][name]
        first = d["repetition_1_vs_repetition_2"]
        assert not first["parameters_bitwise_equal"] and not first["logged_history_identical"]
        assert first["iteration_0_record_identical"] and first["first_logged_iteration_that_differs"] == 500
        same = d["repetition_2_vs_canonical"]
        assert same["parameters_bitwise_equal"] and same["logged_history_identical"] and same["diagnostics_identical"]
    by_position = {e["position"]: e for e in rp["seedorder_diagnostic"]}
    assert [(e["formulation"], e["seed"]) for e in rp["seedorder_diagnostic"]] == [("A", 0), ("B", 0), ("A", 42), ("B", 42)]
    for position in (1, 2):
        c = by_position[position]["vs_canonical"]
        assert not c["parameters_bitwise_equal"] and c["iteration_0_record_identical"]
        assert c["first_logged_iteration_that_differs"] == 500
    for position in (3, 4):
        c = by_position[position]["vs_canonical"]
        assert c["parameters_bitwise_equal"] and c["logged_history_identical"] and c["diagnostics_identical"]
    assert all(rp["random_generators"].values())


def test_each_reference_run_has_reproduction_evidence_of_a_stated_kind(summary):
    evidence = summary["reproducibility"]["canonical_run_evidence"]
    assert len(evidence) == 10
    kinds = {(e["formulation"], e["seed"]): e["kind"] for e in evidence}
    assert kinds[("A", 42)] == kinds[("B", 42)] == "bit-for-bit"
    for e in evidence:
        if e["seed"] == 42:
            assert len(e["bit_for_bit_reproduced_in"]) == 2
            assert not e["same_as_3_october_to_printed_precision"]      # 3 October gave other values for seed 42
        else:   # printed agreement is never reported as bitwise
            assert e["kind"].startswith("same to printed precision") and e["bit_for_bit_reproduced_in"] == []
            assert f"{e['relative_l2_u']:.6e}" == e["relative_l2_u_printed_3_october"]


def test_checkpoint_comparisons_use_no_tolerance():
    data = json.loads((EVIDENCE / "checkpoints.json").read_text())
    assert len(data["checkpoints"]) == 21
    for c in data["comparisons"]:
        a, b = data["checkpoints"][c["a"]], data["checkpoints"][c["b"]]
        assert c["bitwise_equal"] == (a["state_sha256"] == b["state_sha256"]) == (c["parameters_differing"] == 0)
        assert c["bitwise_equal"] == (c["max_absolute_difference"] == 0.0)


# --- documentation -----------------------------------------------------------

def test_tables_in_remote_gpu_md_are_the_recomputed_ones(recomputed):
    text = (REPO / "REMOTE_GPU.md").read_text()
    for name, table in summarize.tables(recomputed).items():
        assert table in text, f"table '{name}' in REMOTE_GPU.md is not the recomputed one"


def test_documentation_keeps_the_cpu_headline_and_the_required_wording():
    readme = (REPO / "README.md").read_text()
    assert "**5.140 × 10⁻³** for seed 42" in readme, "the reported CPU result must stay"
    assert readme.count("Tesla T4") == 1 and "cuda_results/" in readme   # one pointer, no CUDA headline
    text = (REPO / "REMOTE_GPU.md").read_text()
    assert ("In the CUDA sessions examined, run-to-run variation was observed for trainings occurring at the beginning "
            "of a fresh process, whereas later trainings reproduced previously observed checkpoints bit-for-bit. "
            "Reordering the seeds caused the variation to follow run position rather than seed identity.") in text
    assert ("The available experiments do not distinguish a general first-runs/process-state effect from first-use "
            "behaviour associated with each formulation, and no underlying CUDA/PyTorch cause has been established.") in text
    assert "This is not a general CUDA speed-up." in text
    for doc in (readme, text, (EVIDENCE / "README.md").read_text()):
        assert "—" not in doc and "–" not in doc

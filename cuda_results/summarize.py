"""
Recompute every CUDA number reported in REMOTE_GPU.md from the evidence files
in this directory and from the committed CPU results in results/.

    python cuda_results/summarize.py            # print the tables
    python cuda_results/summarize.py --write    # also rewrite summary.json

Nothing here trains or evaluates a network: it only reads JSON and text files.
"""

import argparse
import json
import re
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
CANONICAL = HERE / "kaggle_2026-10-05_full"
SEED42 = HERE / "seed42_repro_2026-10-05"
SEEDORDER = HERE / "seedorder_repro_2026-10-05"
NOTEBOOK_3_OCT = HERE / "kaggle_2026-10-03_notebook_output.txt"

METRICS = {  # label -> path into a run's "metrics"
    "relative_l2_u": ("accuracy", "relative_l2_u"),
    "derivative_mismatch_rms": ("periodicity", "derivative", "rms"),
    "pde_residual_rms": ("pde_residual", "rms"),
    "initial_condition_rms": ("initial_condition", "rms"),
    "value_mismatch_rms": ("periodicity", "value", "rms"),
}
MIB = 2 ** 20


def load(path) -> dict:
    return json.loads(Path(path).read_text())


def get(d: dict, path: tuple):
    for key in path:
        d = d[key]
    return d


def by_key(results: dict) -> dict:
    return {(r["formulation"], r["seed"]): r for r in results["runs"]}


def stats(values) -> dict:
    values = list(values)
    return dict(n=len(values), mean=statistics.mean(values), std=statistics.stdev(values),
                min=min(values), max=max(values))


def science(run: dict) -> dict:
    """What must be equal for two runs to be the same computation: logged history and diagnostics."""
    return dict(history=run["history"], metrics=run["metrics"])


def first_logged_difference(a: dict, b: dict):
    return next((x["epoch"] for x, y in zip(a["history"], b["history"]) if x != y), None)


def quantities(run: dict) -> dict:
    return {**{k: get(run["metrics"], p) for k, p in METRICS.items()}, "final_training_loss": run["final_batch"]["loss"]}


def compare(a: dict, b: dict, state_a: str, state_b: str) -> dict:
    """Exact equality is reported separately from numerical differences. No tolerance is used."""
    qa, qb = quantities(a), quantities(b)
    return dict(
        parameters_bitwise_equal=state_a == state_b,
        logged_history_identical=a["history"] == b["history"],
        diagnostics_identical=a["metrics"] == b["metrics"],
        iteration_0_record_identical=a["history"][0] == b["history"][0],
        first_logged_iteration_that_differs=first_logged_difference(a, b),
        quantities={k: dict(a=qa[k], b=qb[k], exactly_equal=qa[k] == qb[k], absolute_difference=abs(qa[k] - qb[k]),
                            relative_difference=abs(qa[k] - qb[k]) / max(abs(qa[k]), abs(qb[k])))
                    for k in qa})


def parse_3_october() -> dict:
    """Values printed by the 3 October notebook. Printed precision only: no result files were retained."""
    text = NOTEBOOK_3_OCT.read_text()
    table = {(m[1], int(m[2])): m[4] for m in re.finditer(
        r"^([AB])\s+(\d+)\s+(\S+)\s+(\S+)\s+\S+$", text, flags=re.M)}
    timing = {m[1].lower(): dict(train_wall_s=float(m[2]), median_step_ms=float(m[3]))
              for m in re.finditer(r"^\s+(CPU|CUDA)\s+train wall ([\d.]+) s \| median step ([\d.]+) ms", text, flags=re.M)}
    head = re.search(r"^HEAD\s+([0-9a-f]{40})$", text, flags=re.M)[1]
    threads = int(re.search(r"^torch_threads\s+(\d+)$", text, flags=re.M)[1])
    gpu = re.search(r"^gpu_names\s+(.+)$", text, flags=re.M)[1]
    return dict(relative_l2_u_printed=table, timing=timing, head=head, torch_threads=threads, gpu_names=gpu)


def build() -> dict:
    cpu_hist = load(REPO / "results" / "ab_results.json")
    cuda, cpu_ref = load(CANONICAL / "full_cuda" / "ab_results.json"), load(CANONICAL / "cpu_reference" / "ab_results.json")
    meta, smoke = load(CANONICAL / "run_metadata.json"), load(CANONICAL / "smoke_summary.json")
    env_before = load(CANONICAL / "environment_before_install.json")
    ckpt = load(HERE / "checkpoints.json")["checkpoints"]
    H, G = by_key(cpu_hist), by_key(cuda)
    oct3 = parse_3_october()
    seeds, env = cuda["config"]["seeds"], cuda["environment"]
    # Order of events inside the canonical session, from the file times stored in its archive.
    times = {m["name"].split("/", 1)[1]: m["modified"] for m in load(HERE / "archive_listings.json")["archives"]["kaggle-full"]}
    cuda_ckpt = sorted(v for k, v in times.items() if k.startswith("full_cuda/checkpoints/"))

    # --- provenance of the canonical run ---
    provenance = dict(
        run_id=meta["run_id"], platform=meta["platform"], commit=env["git_head"], tree_clean=not env["git_dirty"],
        requested_ref=meta["requested_ref"], head_equals_ref=meta["head_equals_ref"],
        gpu=env["gpu_name"], gpu_names_in_session=env_before["gpu_names"], resolved_device=env["resolved_device"],
        python=env["python"], torch=env["torch"], cuda_runtime=env["cuda_version"], cudnn=env["cudnn_version"],
        numpy=env["numpy"], platform_string=env["platform"], cpu_count=env_before["cpu_count"],
        torch_threads=env["torch_threads"], tests=meta["tests"],
        configuration={k: cuda["config"][k] for k in ("epochs", "seeds", "formulations", "c", "nu", "T", "network",
                                                      "optimizer", "points_per_epoch", "loss_weights", "sampling")},
        configuration_equals_cpu_historical=all(cuda["config"][k] == cpu_hist["config"][k] for k in (
            "epochs", "seeds", "c", "nu", "T", "network", "optimizer", "points_per_epoch", "loss_weights")),
        runs=len(cuda["runs"]), run_order=[[r["formulation"], r["seed"]] for r in cuda["runs"]],
        every_run_on_cuda_with_15000_iterations=all(r["device"] == "cuda" and r["epochs"] == 15000 for r in cuda["runs"]),
        smoke_before_full=dict(smoke_passed=smoke["passed"], smoke_checks=len(smoke["checks"]),
                               smoke_summary_written=times["smoke_01/smoke_summary.json"],
                               first_cuda_checkpoint_written=cuda_ckpt[0], last_cuda_checkpoint_written=cuda_ckpt[-1],
                               cpu_reference_checkpoint_written=times["cpu_reference/checkpoints/A_seed42.pt"],
                               smoke_then_cuda_runs_then_cpu_reference=(
                                   times["smoke_01/smoke_summary.json"] < cuda_ckpt[0] <= cuda_ckpt[-1]
                                   < times["cpu_reference/checkpoints/A_seed42.pt"])),
        cpu_reference=dict(commit=cpu_ref["environment"]["git_head"], device=cpu_ref["environment"]["resolved_device"],
                           torch_threads=cpu_ref["environment"]["torch_threads"], seeds=cpu_ref["config"]["seeds"],
                           formulations=cpu_ref["config"]["formulations"], epochs=cpu_ref["config"]["epochs"],
                           same_platform_string=cpu_ref["environment"]["platform"] == env["platform"],
                           created_utc=cpu_ref["environment"]["created_utc"]))

    # --- five-seed statistics, CPU historical against CUDA ---
    five_seed = {}
    for name in ("A", "B"):
        five_seed[name] = {}
        for metric, path in METRICS.items():
            h = [get(H[(name, s)]["metrics"], path) for s in seeds]
            g = [get(G[(name, s)]["metrics"], path) for s in seeds]
            d = [y - x for x, y in zip(h, g)]
            five_seed[name][metric] = dict(
                cpu_historical=stats(h), cuda=stats(g),
                paired_difference_cuda_minus_cpu=dict(mean=statistics.mean(d), std=statistics.stdev(d),
                                                      standard_error=statistics.stdev(d) / len(d) ** 0.5),
                per_seed=[dict(seed=s, cpu_historical=x, cuda=y) for s, x, y in zip(seeds, h, g)])
    ratio = {m: five_seed["A"][m]["cuda"]["mean"] / five_seed["B"][m]["cuda"]["mean"]
             for m in ("derivative_mismatch_rms", "pde_residual_rms")}
    b_lower = [s for s in seeds if get(G[("B", s)]["metrics"], METRICS["relative_l2_u"])
               < get(G[("A", s)]["metrics"], METRICS["relative_l2_u"])]
    conclusions = dict(
        cuda_A_over_B_derivative_mismatch=ratio["derivative_mismatch_rms"],
        cuda_B_over_A_pde_residual=1 / ratio["pde_residual_rms"],
        cuda_seeds_where_B_has_lower_relative_l2_than_A=b_lower,
        cuda_seeds_where_B_has_higher_relative_l2_than_A=[s for s in seeds if s not in b_lower])

    # --- timing ---
    a42_cuda, a42_cpu = G[("A", 42)], by_key(cpu_ref)[("A", 42)]

    def timing(run: dict) -> dict:
        t = run["timing"]
        return dict(relative_l2_u=get(run["metrics"], METRICS["relative_l2_u"]), train_wall_s=t["train_wall_s"],
                    median_step_ms=t["optimization_step"]["median_step_s"] * 1e3,
                    steps_timed=t["optimization_step"]["steps_timed"], evaluation_s=t["evaluation_s"],
                    inference_ms=t["inference"]["median_s"] * 1e3)

    per_formulation = {name: dict(
        train_wall_s=stats(G[(name, s)]["timing"]["train_wall_s"] for s in seeds),
        median_step_ms=stats(G[(name, s)]["timing"]["optimization_step"]["median_step_s"] * 1e3 for s in seeds))
        for name in ("A", "B")}
    t5 = dict(cpu=timing(a42_cpu), cuda=timing(a42_cuda))
    t3 = oct3["timing"]
    timing_summary = dict(
        scope="formulation A, seed 42, 15000 iterations; CPU and CUDA measured in the same Kaggle session; "
              "CPU with %d torch threads; one run each" % cpu_ref["environment"]["torch_threads"],
        session_2026_10_05=dict(evidence="result files in kaggle_2026-10-05_full/", **t5,
                                cpu_over_cuda_train_wall=t5["cpu"]["train_wall_s"] / t5["cuda"]["train_wall_s"],
                                cpu_over_cuda_median_step=t5["cpu"]["median_step_ms"] / t5["cuda"]["median_step_ms"]),
        session_2026_10_03=dict(evidence="printed notebook output only (kaggle_2026-10-03_notebook_output.txt)",
                                cpu=t3["cpu"], cuda=t3["cuda"], torch_threads=oct3["torch_threads"],
                                cpu_over_cuda_train_wall=t3["cpu"]["train_wall_s"] / t3["cuda"]["train_wall_s"],
                                cpu_over_cuda_median_step=t3["cpu"]["median_step_ms"] / t3["cuda"]["median_step_ms"]),
        cuda_per_formulation_2026_10_05=per_formulation)

    # --- memory (CUDA allocator statistics, ten canonical runs) ---
    memory = {phase: {kind: dict(min_mib=min(r["memory"][phase][f"peak_{kind}_bytes"] for r in cuda["runs"]) / MIB,
                                 max_mib=max(r["memory"][phase][f"peak_{kind}_bytes"] for r in cuda["runs"]) / MIB)
                      for kind in ("allocated", "reserved")} for phase in ("training", "evaluation")}

    # --- reproducibility diagnostics ---
    rep = {n: by_key(load(SEED42 / f"rep{n}" / "ab_results.json")) for n in (1, 2)}
    order = by_key(load(SEEDORDER / "seeds_0_42" / "ab_results.json"))
    state = lambda group, name, seed: ckpt[f"{group}/{name}_seed{seed}"]["state_sha256"]
    seed42 = {name: dict(
        repetition_1_vs_repetition_2=compare(rep[1][(name, 42)], rep[2][(name, 42)],
                                             state("seed42_repro/rep1", name, 42), state("seed42_repro/rep2", name, 42)),
        repetition_1_vs_canonical=compare(rep[1][(name, 42)], G[(name, 42)],
                                          state("seed42_repro/rep1", name, 42), state("canonical", name, 42)),
        repetition_2_vs_canonical=compare(rep[2][(name, 42)], G[(name, 42)],
                                          state("seed42_repro/rep2", name, 42), state("canonical", name, 42)))
        for name in ("A", "B")}
    seedorder = [dict(position=i + 1, formulation=name, seed=seed,
                      vs_canonical=compare(order[(name, seed)], G[(name, seed)],
                                           state("seedorder_repro", name, seed), state("canonical", name, seed)))
                 for i, (name, seed) in enumerate([("A", 0), ("B", 0), ("A", 42), ("B", 42)])]
    rng42, rngorder = load(SEED42 / "rng_state_log.json"), load(SEEDORDER / "rng_state_log.json")
    rng = dict(
        cuda_generator_state_never_changed=len({e["cuda"] for e in rng42 + rngorder}) == 1,
        cpu_generator_same_state_after_every_set_of_runs=len({e["cpu"] for e in rng42[1:] + rngorder[1:]}) == 1,
        cpu_generator_same_state_before_every_set_of_runs=rng42[0]["cpu"] == rngorder[0]["cpu"])
    load_env = lambda d: load(d / "environment.json")
    diagnostics_provenance = {d.name: dict(
        commit=load_env(d)["resolved_head"], tree_clean=load_env(d)["tree_clean"], gpu=load_env(d)["gpu_names"][0],
        torch=load_env(d)["torch"], fresh_process=load_env(d)["fresh_process_evidence"],
        backend_settings=load_env(d)["backend_settings"]) for d in (SEED42, SEEDORDER)}

    # --- independent reproduction evidence for each canonical run ---
    evidence = []
    for name, seed in [(r["formulation"], r["seed"]) for r in cuda["runs"]]:
        value = get(G[(name, seed)]["metrics"], METRICS["relative_l2_u"])
        printed3 = oct3["relative_l2_u_printed"][(name, seed)]
        same_printed = f"{value:.6e}" == printed3
        bitwise = []
        if seed == 42:
            if seed42[name]["repetition_2_vs_canonical"]["parameters_bitwise_equal"] and \
                    science(rep[2][(name, 42)]) == science(G[(name, 42)]):
                bitwise.append("seed-42 diagnostic, repetition 2")
            pos = next(e for e in seedorder if e["formulation"] == name and e["seed"] == 42)["vs_canonical"]
            if pos["parameters_bitwise_equal"] and pos["logged_history_identical"] and pos["diagnostics_identical"]:
                bitwise.append("seed-order diagnostic")
        evidence.append(dict(formulation=name, seed=seed, relative_l2_u=value,
                             bit_for_bit_reproduced_in=bitwise,
                             relative_l2_u_printed_3_october=printed3,
                             same_as_3_october_to_printed_precision=same_printed,
                             kind="bit-for-bit" if bitwise else
                                  "same to printed precision (7 significant digits)" if same_printed else "none"))

    return dict(provenance=provenance, five_seed=five_seed, conclusions=conclusions, timing=timing_summary,
                memory_mib=memory, reproducibility=dict(
                    seed42_diagnostic=seed42, seedorder_diagnostic=seedorder, random_generators=rng,
                    provenance=diagnostics_provenance, canonical_run_evidence=evidence))


# ---------------------------------------------------------------------------
# Tables, exactly as they appear in REMOTE_GPU.md
# ---------------------------------------------------------------------------

def _pm(s: dict) -> str:
    return f"{s['mean']:.2e} ± {s['std']:.2e}"


def tables(summary: dict) -> dict:
    fs, t, mem, rp = summary["five_seed"], summary["timing"], summary["memory_mib"], summary["reproducibility"]
    labels = {"relative_l2_u": "Relative $L^2$ error of $u$", "derivative_mismatch_rms": "RMS of $u_x(0,t) - u_x(1,t)$",
              "pde_residual_rms": "PDE residual, RMS on fixed grid", "initial_condition_rms": "Initial-condition error, RMS",
              "value_mismatch_rms": "RMS of $u(0,t) - u(1,t)$"}
    five = ["| Metric | Formulation | CPU, committed | Tesla T4 | Paired difference, T4 − CPU |", "|---|---|---|---|---|"]
    for metric, label in labels.items():
        for name in ("A", "B"):
            e = fs[name][metric]; d = e["paired_difference_cuda_minus_cpu"]
            five.append(f"| {label} | {name} | {_pm(e['cpu_historical'])} | {_pm(e['cuda'])} | "
                        f"{d['mean']:+.2e} ± {d['std']:.2e} |")

    per_seed = ["| Seed | A, CPU committed | A, Tesla T4 | B, CPU committed | B, Tesla T4 |", "|---|---|---|---|---|"]
    for a, b in zip(fs["A"]["relative_l2_u"]["per_seed"], fs["B"]["relative_l2_u"]["per_seed"]):
        per_seed.append(f"| {a['seed']} | {a['cpu_historical']:.3e} | {a['cuda']:.3e} | {b['cpu_historical']:.3e} | {b['cuda']:.3e} |")

    s5, s3 = t["session_2026_10_05"], t["session_2026_10_03"]
    timing = ["| Session | Evidence | CPU, 2 threads | Tesla T4 | CPU / T4, wall time | CPU / T4, step time |",
              "|---|---|---|---|---|---|",
              f"| 3 October | printed notebook output | {s3['cpu']['train_wall_s']:.1f} s, {s3['cpu']['median_step_ms']:.2f} ms per step | "
              f"{s3['cuda']['train_wall_s']:.1f} s, {s3['cuda']['median_step_ms']:.2f} ms per step | "
              f"{s3['cpu_over_cuda_train_wall']:.2f} | {s3['cpu_over_cuda_median_step']:.2f} |",
              f"| 5 October | result files | {s5['cpu']['train_wall_s']:.1f} s, {s5['cpu']['median_step_ms']:.2f} ms per step | "
              f"{s5['cuda']['train_wall_s']:.1f} s, {s5['cuda']['median_step_ms']:.2f} ms per step | "
              f"{s5['cpu_over_cuda_train_wall']:.2f} | {s5['cpu_over_cuda_median_step']:.2f} |"]

    pf = t["cuda_per_formulation_2026_10_05"]
    per_form = ["| Formulation | Training wall time, five seeds | Median step time, five seeds |", "|---|---|---|"]
    for name in ("A", "B"):
        w, s = pf[name]["train_wall_s"], pf[name]["median_step_ms"]
        per_form.append(f"| {name} | {w['mean']:.1f} s ({w['min']:.1f} to {w['max']:.1f}) | {s['mean']:.2f} ms ({s['min']:.2f} to {s['max']:.2f}) |")

    memory = ["| Phase | Peak allocated | Peak reserved |", "|---|---|---|"]
    for phase in ("training", "evaluation"):
        a, r = mem[phase]["allocated"], mem[phase]["reserved"]
        rng = lambda x: f"{x['max_mib']:.1f} MiB" if round(x["min_mib"], 1) == round(x["max_mib"], 1) else f"{x['min_mib']:.1f} to {x['max_mib']:.1f} MiB"
        memory.append(f"| {phase.capitalize()} | {rng(a)} | {rng(r)} |")

    yes = lambda b: "yes" if b else "no"
    rep = ["| Run | Quantity | Repetition 1 | Repetition 2 | Relative difference | Parameters bit-for-bit equal |", "|---|---|---|---|---|---|"]
    for name in ("A", "B"):
        c = rp["seed42_diagnostic"][name]["repetition_1_vs_repetition_2"]
        for q, label in (("relative_l2_u", "relative $L^2$"), ("derivative_mismatch_rms", "derivative mismatch RMS"),
                         ("pde_residual_rms", "PDE residual RMS"), ("final_training_loss", "final training loss")):
            row = c["quantities"][q]
            rep.append(f"| {name}/42 | {label} | {row['a']:.4e} | {row['b']:.4e} | {row['relative_difference']:.1%} | {yes(c['parameters_bitwise_equal'])} |")

    order = ["| Position | Run | Relative $L^2$, this session | Relative $L^2$, 5 October | Iteration-0 record identical | First logged iteration that differs | Parameters, history and diagnostics bit-for-bit equal |",
             "|---|---|---|---|---|---|---|"]
    for e in rp["seedorder_diagnostic"]:
        c = e["vs_canonical"]; row = c["quantities"]["relative_l2_u"]
        same = c["parameters_bitwise_equal"] and c["logged_history_identical"] and c["diagnostics_identical"]
        order.append(f"| {e['position']} | {e['formulation']}/{e['seed']} | {row['a']:.4e} | {row['b']:.4e} | "
                     f"{yes(c['iteration_0_record_identical'])} | {c['first_logged_iteration_that_differs'] or 'none'} | {yes(same)} |")

    ev = ["| Run | Relative $L^2$ | Independent reproduction | Evidence |", "|---|---|---|---|"]
    for e in rp["canonical_run_evidence"]:
        where = ("; ".join(e["bit_for_bit_reproduced_in"]) if e["bit_for_bit_reproduced_in"]
                 else f"3 October session printed {e['relative_l2_u_printed_3_october']}")
        ev.append(f"| {e['formulation']}/{e['seed']} | {e['relative_l2_u']:.6e} | {e['kind']} | {where} |")
    return dict(five_seed="\n".join(five), per_seed="\n".join(per_seed), timing="\n".join(timing),
                per_formulation="\n".join(per_form), memory="\n".join(memory), seed42="\n".join(rep),
                seedorder="\n".join(order), canonical_evidence="\n".join(ev))


def _jsonable(obj):
    if isinstance(obj, dict):
        return {(f"{k[0]}/{k[1]}" if isinstance(k, tuple) else k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    return obj


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--write", action="store_true", help="rewrite summary.json from the evidence files")
    args = ap.parse_args(argv)
    summary = _jsonable(build())
    for name, text in tables(summary).items():
        print(f"\n[{name}]\n{text}")
    if args.write:
        (HERE / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
        print(f"\nwrote {HERE / 'summary.json'}")
    return summary


if __name__ == "__main__":
    main()

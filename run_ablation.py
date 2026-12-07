"""
One-factor-at-a-time test of why DeepXDE trains formulation B to a lower error.

The DeepXDE comparison differs from this repository's formulation B in three
ways: initialisation (Glorot normal), the PDE-residual point set (DeepXDE also
uses the IC and boundary points) and the random streams. The first two are
switched on in `pinn.train` here, one at a time and then together, with
everything else, including every training batch for a given seed, identical to
the committed formulation-B runs. Each configuration is therefore paired seed
by seed with `results/ab_results.json` (formulation B), which reproduces bit for
bit from the current code.

    uv run python run_ablation.py --seeds 42 0 1 2 3

Writes `results/<run-id>/ablation_results.json` and `ablation_results.csv`
(same metric columns as `run_ab.py`), plus per-run records and checkpoints.
"""

import argparse
import csv
import time

import diagnostics
import pinn
import runs as runlib
from run_ab import FLAT, get, stats

CONFIGS = {
    "B_glorot": dict(init="glorot_normal", pde_on_ic_bc=False),
    "B_pde_ic_bc": dict(init="default", pde_on_ic_bc=True),
    "B_both": dict(init="glorot_normal", pde_on_ic_bc=True),
}


def run_one(name, seed, epochs, run_dir, overwrite=False) -> dict:
    t0 = time.perf_counter()
    model, history = pinn.train(n_epochs=epochs, derivative_bc=True, seed=seed, verbose=False,
                                return_history=True, **CONFIGS[name])
    runtime = time.perf_counter() - t0
    pinn.save_checkpoint(model, runlib.safe_output_path(run_dir / "checkpoints" / f"{name}_seed{seed}.pt",
                                                        overwrite))
    metrics = diagnostics.all_metrics(model)
    result = dict(config=name, **CONFIGS[name], derivative_bc=True, seed=seed, epochs=epochs, device="cpu",
                  runtime_s=runtime, final_batch=history[-1], history=history, metrics=metrics)
    runlib.write_json(run_dir / "runs" / f"{name}_seed{seed}.json", result, overwrite)
    print(f"{name:12s} seed={seed:<3d} rel_L2={metrics['accuracy']['relative_l2_u']:.3e} "
          f"pde_rms={metrics['pde_residual']['rms']:.2e} ic_rms={metrics['initial_condition']['rms']:.2e} "
          f"deriv_rms={metrics['periodicity']['derivative']['rms']:.2e} train={runtime:.1f}s", flush=True)
    return result


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 0, 1, 2, 3])
    ap.add_argument("--epochs", type=int, default=15000)
    ap.add_argument("--configs", nargs="+", default=list(CONFIGS), choices=list(CONFIGS))
    ap.add_argument("--note", default=None)
    ap.add_argument("--results-root", default="results")
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args(argv)

    run_dir = runlib.make_run_dir("cpu", args.results_root, args.run_id, args.overwrite)
    out = runlib.safe_output_path(run_dir / "ablation_results.json", args.overwrite)
    csv_path = runlib.safe_output_path(out.with_suffix(".csv"), args.overwrite)
    provenance = runlib.provenance("cpu", "cpu")
    provenance["source_sha256"]["run_ablation.py"] = runlib.sha256(runlib.HERE / "run_ablation.py")

    results = [run_one(name, s, args.epochs, run_dir, args.overwrite)
               for s in args.seeds for name in args.configs]
    summary = {name: {col: stats([get(r["metrics"], p) for r in results if r["config"] == name])
                      for col, p in FLAT.items()} for name in args.configs}
    config = dict(purpose="one-factor-at-a-time explanation of the DeepXDE/base-study gap, formulation B",
                  configs={k: CONFIGS[k] for k in args.configs}, seeds=args.seeds, epochs=args.epochs,
                  baseline="results/ab_results.json, formulation B (same seeds, identical batches)",
                  note=args.note)
    runlib.write_json(out, dict(config=config, environment=provenance, summary=summary, runs=results),
                      args.overwrite)
    with csv_path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["config", "init", "pde_on_ic_bc", "seed", "runtime_s", *FLAT])
        for r in results:
            w.writerow([r["config"], r["init"], r["pde_on_ic_bc"], r["seed"], f"{r['runtime_s']:.1f}",
                        *[f"{get(r['metrics'], p):.6e}" for p in FLAT.values()]])
    print(f"wrote {out} and {csv_path}")
    return run_dir


if __name__ == "__main__":
    main()

"""
Controlled comparison of the two periodic boundary formulations.

  A  value periodicity only:           u(0,t) = u(1,t)            (original)
  B  value + derivative periodicity:   additionally u_x(0,t) = u_x(1,t)

For each seed both formulations use the same initialisation, the same random
batches (the RNG stream is identical), the same optimiser, schedule, epochs and
unit loss weights. The only difference is the extra derivative-mismatch term in B.

Every metric is computed after training by `diagnostics`, independently of the
training loss. Each execution writes into its own new directory
`results/<run-id>/` (run id: UTC timestamp, resolved device, git SHA):

    ab_results.json, ab_results.csv    aggregate over all runs
    runs/<F>_seed<S>.json              one record per run
    checkpoints/<F>_seed<S>.pt         CPU-portable state dicts

Nothing is cached or resumed: every run of every execution is trained, so a
result can never come from another device or another epoch count. The committed
historical files directly under results/ are never written.

    python run_ab.py --seeds 42 0 1 2 3
    python run_ab.py --seeds 42 0 1 2 3 --device cuda
"""

import argparse
import csv
import time
from pathlib import Path

import numpy as np

import diagnostics
import pinn
import runs as runlib
from device import (CHOICES, StepTimer, memory_stats, reset_peak_memory, resolve_device,
                    synchronize, time_inference)

FORMULATIONS = {"A": False, "B": True}  # name -> derivative_bc

FLAT = {  # CSV column -> path into the metrics dict
    "rel_l2_u": ("accuracy", "relative_l2_u"),
    "rel_l2_ux": ("accuracy", "relative_l2_ux"),
    "max_abs_err_u": ("accuracy", "max_abs_error_u"),
    "pde_res_rms": ("pde_residual", "rms"),
    "pde_res_max": ("pde_residual", "max_abs"),
    "ic_rms": ("initial_condition", "rms"),
    "ic_max": ("initial_condition", "max_abs"),
    "value_per_rms": ("periodicity", "value", "rms"),
    "value_per_max": ("periodicity", "value", "max_abs"),
    "deriv_per_rms": ("periodicity", "derivative", "rms"),
    "deriv_per_max": ("periodicity", "derivative", "max_abs"),
    "deriv_per_rms_rel": ("periodicity", "derivative_rms_relative_to_exact_ux"),
    "diff_flux_rms": ("periodicity", "diffusive_flux", "rms"),
    "total_flux_rms": ("periodicity", "total_flux", "rms"),
    "total_flux_max": ("periodicity", "total_flux", "max_abs"),
}


def get(d: dict, path: tuple):
    for key in path:
        d = d[key]
    return d


def run_one(name: str, seed: int, epochs: int, device, run_dir: Path,
            overwrite: bool = False) -> dict:
    """Train and evaluate one network on `device`. Always trains: there is no cache."""
    timer = StepTimer(device)

    # --- training: synchronised wall time and CUDA peak memory ---
    reset_peak_memory(device)
    synchronize(device)
    t0 = time.perf_counter()
    model, history = pinn.train(n_epochs=epochs, derivative_bc=FORMULATIONS[name], seed=seed,
                                verbose=False, return_history=True, device=device, timer=timer)
    synchronize(device)
    runtime = time.perf_counter() - t0
    train_memory = memory_stats(device)

    pinn.save_checkpoint(model, runlib.safe_output_path(
        run_dir / "checkpoints" / f"{name}_seed{seed}.pt", overwrite))

    # --- evaluation: its own time and its own memory window ---
    reset_peak_memory(device)
    synchronize(device)
    t0 = time.perf_counter()
    metrics = diagnostics.all_metrics(model, device=device)
    synchronize(device)
    evaluation_s = time.perf_counter() - t0
    eval_memory = memory_stats(device)

    result = dict(formulation=name, derivative_bc=FORMULATIONS[name], seed=seed, epochs=epochs,
                  device=str(device), runtime_s=runtime,
                  timing=dict(train_wall_s=runtime, optimization_step=timer.summary(),
                              evaluation_s=evaluation_s, inference=time_inference(model, device)),
                  memory=dict(training=train_memory, evaluation=eval_memory),
                  final_batch=history[-1], history=history, metrics=metrics)
    runlib.write_json(run_dir / "runs" / f"{name}_seed{seed}.json", result, overwrite)
    step = result["timing"]["optimization_step"]["median_step_s"]
    print(f"{name} seed={seed:<3d} {device} rel_L2={metrics['accuracy']['relative_l2_u']:.3e} "
          f"value_rms={metrics['periodicity']['value']['rms']:.2e} "
          f"deriv_rms={metrics['periodicity']['derivative']['rms']:.2e} "
          f"train={runtime:.1f}s step={'n/a' if step is None else f'{step * 1e3:.2f}ms'}", flush=True)
    return result


def stats(values) -> dict:
    v = np.asarray(values, dtype=float)
    return dict(mean=float(v.mean()), std=float(v.std(ddof=1)) if len(v) > 1 else None,
                median=float(np.median(v)), min=float(v.min()), max=float(v.max()))


def main(argv=None) -> Path:
    """Run the comparison. Returns the run directory."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 0, 1, 2, 3])
    ap.add_argument("--epochs", type=int, default=15000)
    ap.add_argument("--formulations", nargs="+", default=list(FORMULATIONS), choices=list(FORMULATIONS))
    ap.add_argument("--note", default=None, help="free-text caveat stored in the result config")
    ap.add_argument("--device", choices=CHOICES, default="cpu",
                    help="cpu (default), mps, cuda, or auto (cuda, then mps, then cpu)")
    ap.add_argument("--results-root", default="results", help="parent of the new run directory")
    ap.add_argument("--run-id", default=None, help="default: <UTC time>_<device>_<git sha>")
    ap.add_argument("--overwrite", action="store_true",
                    help="allow replacing an existing run directory (every run is still retrained; "
                         "tracked files are never replaced)")
    args = ap.parse_args(argv)

    device = resolve_device(args.device)
    run_dir = runlib.make_run_dir(device, args.results_root, args.run_id, args.overwrite)
    out = runlib.safe_output_path(run_dir / "ab_results.json", args.overwrite)
    csv_path = runlib.safe_output_path(out.with_suffix(".csv"), args.overwrite)
    provenance = runlib.provenance(args.device, device)
    print(f"device: requested {args.device}, resolved {device}; run directory: {run_dir}", flush=True)

    runs = [run_one(name, seed, args.epochs, device, run_dir, args.overwrite)
            for seed in args.seeds for name in args.formulations]

    summary = {name: {"n_seeds": len(args.seeds),
                      **{col: stats([get(r["metrics"], p) for r in runs if r["formulation"] == name])
                         for col, p in FLAT.items()},
                      "runtime_s": stats([r["runtime_s"] for r in runs if r["formulation"] == name])}
               for name in args.formulations}
    config = dict(
        pde="u_t + c u_x = nu u_xx on x in [0,1], t in [0,T]", c=pinn.C, nu=pinn.NU, T=pinn.T,
        network=dict(width=64, depth=4, activation="tanh"),
        optimizer="Adam, lr 1e-3, StepLR(step 5000, gamma 0.5)", epochs=args.epochs,
        points_per_epoch=dict(pde=2000, ic=200, bc=100), resampled_every_epoch=True,
        sampling="CPU generator, then transferred to the device",
        loss_weights=dict(pde=1.0, ic=1.0, bc_value=1.0, bc_derivative_B_only=1.0),
        formulations=args.formulations, seeds=args.seeds, note=args.note,
        requested_device=args.device, resolved_device=str(device), evaluation=dict(
            accuracy_grid="300 x 150 uniform (x in [0,1], t in [0,T]), as in pinn.plot",
            pde_residual_grid="201 x 101 uniform including boundaries",
            initial_condition_grid="1001 uniform x at t=0",
            periodicity_grid="2001 uniform t in [0,T]",
            reference="exact solution, float64, on CPU"))
    runlib.write_json(out, dict(config=config, environment=provenance, summary=summary, runs=runs),
                      args.overwrite)

    with csv_path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["formulation", "seed", "runtime_s", *FLAT,
                    "final_batch_loss", "final_batch_pde", "final_batch_ic", "final_batch_bc_u",
                    "final_batch_bc_ux", "device", "epochs", "median_step_s"])
        for r in runs:
            fb = r["final_batch"]
            step = r["timing"]["optimization_step"]["median_step_s"]
            w.writerow([r["formulation"], r["seed"], f"{r['runtime_s']:.1f}",
                        *[f"{get(r['metrics'], p):.6e}" for p in FLAT.values()],
                        *[("" if fb[k] is None else f"{fb[k]:.6e}") for k in
                          ("loss", "pde", "ic", "bc_u", "bc_ux")],
                        r["device"], r["epochs"], "" if step is None else f"{step:.6e}"])
    print(f"wrote {out} and {csv_path}")
    return run_dir


if __name__ == "__main__":
    main()

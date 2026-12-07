"""
DeepXDE comparison: formulation B trained with DeepXDE (PyTorch backend) on CPU.

Each seed is trained for the same budget as the base study and scored by
`diagnostics.all_metrics` on the same grids, so the CSV columns are those of
`run_ab.py`. Writes into a new `results/<run-id>/`:

    deepxde_results.json, deepxde_results.csv
    runs/deepxde_seed<S>.json, checkpoints/deepxde_seed<S>.pt

    DDE_BACKEND=pytorch uv run --group deepxde python run_deepxde.py --seeds 42 0 1 2 3
"""

import argparse
import csv
import os
import time

os.environ.setdefault("DDE_BACKEND", "pytorch")

import numpy as np  # noqa: E402
import torch  # noqa: E402

import deepxde_comparison as dc  # noqa: E402
import diagnostics  # noqa: E402
import pinn  # noqa: E402
import runs as runlib  # noqa: E402
from run_ab import FLAT, get, stats  # noqa: E402


def run_one(seed: int, iterations: int, resample_every: int, run_dir, overwrite=False) -> dict:
    t0 = time.perf_counter()
    model, loss_history = dc.train(seed=seed, iterations=iterations, resample_every=resample_every)
    runtime = time.perf_counter() - t0
    module = dc.DeepXDEAsModule(model)
    ckpt = runlib.safe_output_path(run_dir / "checkpoints" / f"deepxde_seed{seed}.pt", overwrite)
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save({k: v.detach().cpu() for k, v in module.state_dict().items()}, ckpt)
    metrics = diagnostics.all_metrics(module)
    final = [float(v) for v in loss_history.loss_train[-1]]
    history = [dict(step=int(s), pde=float(l[0]), bc_u=float(l[1]), bc_ux=float(l[2]), ic=float(l[3]))
               for s, l in zip(loss_history.steps, loss_history.loss_train)]
    result = dict(implementation="deepxde", formulation="B", seed=seed, iterations=iterations,
                  device="cpu", runtime_s=runtime,
                  final_batch=dict(loss=sum(final), pde=final[0], bc_u=final[1], bc_ux=final[2], ic=final[3]),
                  history=history, metrics=metrics)
    runlib.write_json(run_dir / "runs" / f"deepxde_seed{seed}.json", result, overwrite)
    print(f"deepxde seed={seed:<3d} rel_L2={metrics['accuracy']['relative_l2_u']:.3e} "
          f"deriv_rms={metrics['periodicity']['derivative']['rms']:.2e} "
          f"pde_rms={metrics['pde_residual']['rms']:.2e} train={runtime:.1f}s", flush=True)
    return result


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 0, 1, 2, 3])
    ap.add_argument("--iterations", type=int, default=15000)
    ap.add_argument("--resample-every", type=int, default=1,
                    help="redraw all training points every N iterations (0: fixed points)")
    ap.add_argument("--note", default=None)
    ap.add_argument("--results-root", default="results")
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args(argv)

    dde = dc.import_deepxde()
    run_dir = runlib.make_run_dir("cpu", args.results_root, args.run_id, args.overwrite)
    out = runlib.safe_output_path(run_dir / "deepxde_results.json", args.overwrite)
    csv_path = runlib.safe_output_path(out.with_suffix(".csv"), args.overwrite)
    provenance = runlib.provenance("cpu", "cpu")
    provenance["deepxde"] = dde.__version__
    for f in ("deepxde_comparison.py", "run_deepxde.py"):
        provenance["source_sha256"][f] = runlib.sha256(runlib.HERE / f)

    results = [run_one(s, args.iterations, args.resample_every, run_dir, args.overwrite) for s in args.seeds]
    summary = {col: stats([get(r["metrics"], p) for r in results]) for col, p in FLAT.items()}
    summary["runtime_s"] = stats([r["runtime_s"] for r in results])
    config = dict(
        implementation=f"DeepXDE {dde.__version__}, PyTorch backend, CPU",
        pde="u_t + c u_x = nu u_xx on x in [0,1], t in [0,T]", c=pinn.C, nu=pinn.NU, T=pinn.T,
        formulation="B: periodic value and derivative",
        network=dict(width=64, depth=4, activation="tanh", initializer="Glorot normal"),
        optimizer="Adam, lr 1e-3, StepLR(step 5000, gamma 0.5)", iterations=args.iterations,
        points_per_iteration=dict(pde=dc.NUM_DOMAIN, ic=dc.NUM_INITIAL, bc_pairs=dc.NUM_BOUNDARY // 2),
        resample_every=args.resample_every, sampling="numpy uniform (DeepXDE 'pseudo')",
        loss_weights=dict(pde=1.0, ic=1.0, bc_value=1.0, bc_derivative=1.0),
        seeds=args.seeds, note=args.note,
        evaluation="diagnostics.all_metrics, same grids as run_ab.py")
    runlib.write_json(out, dict(config=config, environment=provenance, summary=summary, runs=results),
                      args.overwrite)
    with csv_path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["implementation", "formulation", "seed", "runtime_s", *FLAT,
                    "final_batch_loss", "final_batch_pde", "final_batch_ic", "final_batch_bc_u",
                    "final_batch_bc_ux", "device", "iterations"])
        for r in results:
            fb = r["final_batch"]
            w.writerow(["deepxde", "B", r["seed"], f"{r['runtime_s']:.1f}",
                        *[f"{get(r['metrics'], p):.6e}" for p in FLAT.values()],
                        *[f"{fb[k]:.6e}" for k in ("loss", "pde", "ic", "bc_u", "bc_ux")],
                        "cpu", r["iterations"]])
    print(f"wrote {out} and {csv_path}")
    return run_dir


if __name__ == "__main__":
    main()

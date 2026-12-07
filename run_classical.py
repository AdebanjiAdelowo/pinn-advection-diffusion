"""
Classical baselines on CPU: Crank-Nicolson finite differences and the Fourier reference.

Writes `results/<run-id>/classical_results.json` and `classical_results.csv` with

  * a grid-refinement study of Crank-Nicolson (h and dt refined together, dt = h),
    error against the exact solution on each grid's own nodes, observed order;
  * Crank-Nicolson on the 300 x 150 grid used to score the PINNs (n = 299 periodic
    nodes plus the duplicate x = 1), relative L2 error computed as in `diagnostics`;
  * the Fourier spectral reference (`fourier_reference.spectral_solution`, 64 modes)
    on the same grid.

Wall times are medians over repeats on one CPU process.

    uv run python run_classical.py
"""

import argparse
import csv
import time

import numpy as np

import classical_baselines as cb
import fourier_reference as fr
import runs as runlib


def timed(fn, repeats):
    times, out = [], None
    for _ in range(repeats):
        t0 = time.perf_counter()
        out = fn()
        times.append(time.perf_counter() - t0)
    return out, float(np.median(times))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--results-root", default="results")
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args(argv)

    run_dir = runlib.make_run_dir("cpu", args.results_root, args.run_id, args.overwrite)
    out = runlib.safe_output_path(run_dir / "classical_results.json", args.overwrite)
    csv_path = runlib.safe_output_path(out.with_suffix(".csv"), args.overwrite)
    provenance = runlib.provenance("cpu", "cpu")
    for f in ("classical_baselines.py", "fourier_reference.py", "run_classical.py"):
        provenance["source_sha256"][f] = runlib.sha256(runlib.HERE / f)

    convergence = cb.convergence_study(repeats=args.repeats)

    X, Tt = np.meshgrid(np.linspace(0, 1, 300), np.linspace(0, cb.T, 150), indexing="ij")
    ref = cb.exact(X, Tt)
    (x, t, U, dt), cn_wall = timed(cb.on_pinn_grid, args.repeats)
    assert np.array_equal(x[:, None] * np.ones_like(Tt), X) and np.allclose(t[None, :] * np.ones_like(X), Tt)
    S, sp_wall = timed(lambda: fr.spectral_solution(X, Tt, n_modes=64), args.repeats)
    on_grid = [
        dict(method="crank_nicolson_fd", n=299, dt=float(dt), relative_l2_u=cb.relative_l2(U, ref),
             max_abs_error_u=float(np.max(np.abs(U - ref))), wall_s_median=cn_wall,
             periodicity="exact by construction"),
        dict(method="fourier_spectral", n=64, dt=None, relative_l2_u=cb.relative_l2(S, ref),
             max_abs_error_u=float(np.max(np.abs(S - ref))), wall_s_median=sp_wall,
             periodicity="exact by construction"),
    ]
    config = dict(pde="u_t + c u_x = nu u_xx, periodic on [0,1), t in [0,T]", c=cb.C, nu=cb.NU, T=cb.T,
                  crank_nicolson="central differences (2nd order) + Crank-Nicolson (2nd order), dense LU, float64",
                  spectral="64-mode Fourier synthesis of the evolved coefficients, float64",
                  evaluation_grid="300 x 150 uniform, as for the PINNs", repeats=args.repeats)
    runlib.write_json(out, dict(config=config, environment=provenance, convergence=convergence,
                                on_pinn_grid=on_grid), args.overwrite)
    with csv_path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["study", "method", "n", "dt", "relative_l2_u", "max_abs_error_u", "observed_order",
                    "wall_s_median"])
        for r in convergence:
            w.writerow(["convergence", "crank_nicolson_fd", r["n"], f"{r['dt']:.6e}", f"{r['relative_l2_u']:.6e}",
                        f"{r['max_abs_error_u']:.6e}", f"{r.get('observed_order', float('nan')):.4f}",
                        f"{r['wall_s_median']:.6e}"])
        for r in on_grid:
            w.writerow(["pinn_grid", r["method"], r["n"], "" if r["dt"] is None else f"{r['dt']:.6e}",
                        f"{r['relative_l2_u']:.6e}", f"{r['max_abs_error_u']:.6e}", "",
                        f"{r['wall_s_median']:.6e}"])
    for r in convergence:
        print(f"CN n={r['n']:4d} dt={r['dt']:.3e} rel_L2={r['relative_l2_u']:.3e} "
              f"order={r.get('observed_order', float('nan')):.2f} wall={r['wall_s_median']:.2e}s")
    for r in on_grid:
        print(f"{r['method']} on PINN grid: rel_L2={r['relative_l2_u']:.3e} wall={r['wall_s_median']:.2e}s")
    print(f"wrote {out} and {csv_path}")
    return run_dir


if __name__ == "__main__":
    main()

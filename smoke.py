"""
Short device smoke test of the existing experiment. It is not a benchmark and
its errors are not results: 200 iterations do not train the network.

    python smoke.py --device cuda
    python smoke.py --device mps
    python smoke.py                  # CPU

For formulations A and B (seed 42) it trains for a few iterations on the chosen
device and checks device placement, finite losses, a decreasing loss, the
autograd residual, sample identity with CPU, the diagnostics, and that the
checkpoint loads and evaluates on CPU. Everything is written to a new
`results/<run-id>/` directory; `smoke_summary.json` holds every check with the
measured value and the tolerance.

The decreasing-loss check uses one fixed validation batch: the loss of the
untrained network and of the trained network are evaluated on the same points.
(The losses logged during training come from a new random batch at every
iteration, so two of them are not directly comparable.) The validation batch is
drawn from its own generator and the training run re-seeds itself, so training
uses exactly the batches and the random stream it uses without this check.

Tolerances (float32 unless stated; measured CPU against MPS at the time of writing):
  exact-solution residual, float64     < 1e-10  (same bound as the test suite)
  exact-solution residual, float32     < 1e-4   (measured 6e-7; terms are O(10), eps 1.2e-7)
  device vs CPU residual, same weights < 1e-5   (measured 7e-8 for residuals of size 0.1)
  device vs CPU forward, same weights  < 1e-5   (measured 1e-7 for outputs of size 1)
"""

import argparse
import copy
import math
import sys
import time

import torch

import diagnostics
import pinn
import runs as runlib
from device import (CHOICES, StepTimer, memory_stats, reset_peak_memory, resolve_device,
                    synchronize, time_inference)

MAX_EPOCHS = 2000  # a smoke test must stay far from the 15000-iteration experiment
FIXED_BATCH_SEED = 20261003  # seed of the validation generator; unrelated to any training seed
TOL_EXACT_F64, TOL_EXACT_F32, TOL_RESIDUAL, TOL_FORWARD = 1e-10, 1e-4, 1e-5, 1e-5


def _finite(obj) -> bool:
    if isinstance(obj, dict):
        return all(_finite(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return all(_finite(v) for v in obj)
    return obj is None or isinstance(obj, (str, bool)) or math.isfinite(obj)


def fixed_batch(device="cpu") -> dict:
    """One fixed validation batch with the point counts of a training batch.

    It is drawn on CPU from its own generator and then moved, so it is the same on
    every device and on every call, and the global (training) RNG is not touched.
    """
    g = torch.Generator().manual_seed(FIXED_BATCH_SEED)
    batch = dict(x_ic=torch.rand(200, 1, generator=g), t_bc=torch.rand(100, 1, generator=g) * pinn.T,
                 x_pde=torch.rand(2000, 1, generator=g), t_pde=torch.rand(2000, 1, generator=g) * pinn.T)
    return {k: v.to(device) for k, v in batch.items()}


def fixed_batch_loss(model, batch: dict, derivative_bc: bool) -> dict:
    """The loss of `pinn.train` (same terms, unit weights) evaluated on `batch`."""
    x_ic, t_ic = batch["x_ic"], torch.zeros_like(batch["x_ic"])
    loss_ic = torch.mean((model(x_ic, t_ic) - pinn.u_exact(x_ic, t_ic)) ** 2)
    loss_bc_u, loss_bc_ux = pinn.periodic_bc_losses(model, batch["t_bc"], derivative_bc)
    loss_bc = loss_bc_u if loss_bc_ux is None else loss_bc_u + loss_bc_ux
    x = batch["x_pde"].clone().requires_grad_(True)
    t = batch["t_pde"].clone().requires_grad_(True)
    loss_pde = torch.mean(pinn.pde_residual(model, x, t) ** 2)
    loss = loss_ic + loss_bc + loss_pde
    return dict(loss=loss.item(), pde=loss_pde.item(), ic=loss_ic.item(), bc_u=loss_bc_u.item(),
                bc_ux=None if loss_bc_ux is None else loss_bc_ux.item())


def _grid(nx: int = 300, nt: int = 150):
    x, t = torch.meshgrid(torch.linspace(0, 1, nx), torch.linspace(0, pinn.T, nt), indexing="ij")
    return x.reshape(-1, 1), t.reshape(-1, 1)


def main(argv=None) -> dict:
    """Run the smoke test. Returns the summary (key `passed`, key `run_dir`)."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", choices=CHOICES, default="cpu")
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--results-root", default="results")
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args(argv)
    if not 2 <= args.epochs <= MAX_EPOCHS:
        ap.error(f"--epochs must be between 2 and {MAX_EPOCHS} for a smoke test")

    device = resolve_device(args.device)
    run_dir = runlib.make_run_dir(device, args.results_root,
                                  args.run_id or "smoke_" + runlib.new_run_id(device), args.overwrite)
    summary_path = runlib.safe_output_path(run_dir / "smoke_summary.json", args.overwrite)
    print(f"device: requested {args.device}, resolved {device}; run directory: {run_dir}", flush=True)
    checks = []

    def check(name: str, ok: bool, **detail):
        checks.append(dict(name=name, passed=bool(ok), **detail))
        print(f"  [{'ok' if ok else 'FAIL'}] {name}  {detail if detail else ''}", flush=True)

    # --- the first sampled batch is the CPU batch, exactly ---
    torch.manual_seed(args.seed)
    on_cpu = pinn.sample_batch("cpu")
    torch.manual_seed(args.seed)
    on_dev = pinn.sample_batch(device)
    check("first sampled batch equals the CPU batch exactly",
          all(torch.equal(a.detach(), b.detach().cpu()) for a, b in zip(on_cpu, on_dev)))
    x_pde, t_pde = on_dev[3], on_dev[4]
    check("derivative inputs are leaf tensors on the device",
          all(v.is_leaf and v.requires_grad and v.device.type == device.type for v in (x_pde, t_pde)),
          input_device=str(x_pde.device))

    # --- autograd: exact solution has zero residual on the device ---
    dtype = torch.float32 if device.type == "mps" else torch.float64  # MPS has no float64
    tol = TOL_EXACT_F32 if device.type == "mps" else TOL_EXACT_F64
    torch.manual_seed(args.seed)
    x = torch.rand(500, 1, dtype=dtype).to(device).requires_grad_(True)
    t = (torch.rand(500, 1, dtype=dtype) * pinn.T).to(device).requires_grad_(True)
    r_exact = pinn.pde_residual(diagnostics.ExactSolution(), x, t).abs().max().item()
    check("exact solution satisfies the PDE through autograd on the device", r_exact < tol,
          max_abs_residual=r_exact, tolerance=tol, dtype=str(dtype))

    # --- autograd: same weights and points give the CPU residual ---
    torch.manual_seed(args.seed)
    net = pinn.PINN()
    x, t = torch.rand(2000, 1), torch.rand(2000, 1) * pinn.T
    r_cpu = pinn.pde_residual(net, x.clone().requires_grad_(True), t.clone().requires_grad_(True)).detach()
    r_dev = pinn.pde_residual(copy.deepcopy(net).to(device), x.to(device).requires_grad_(True),
                              t.to(device).requires_grad_(True)).detach().cpu()
    diff = (r_cpu - r_dev).abs().max().item()
    check("float32 PDE residual on the device agrees with CPU (same weights, same points)",
          diff < TOL_RESIDUAL, max_abs_difference=diff, tolerance=TOL_RESIDUAL,
          residual_scale=r_cpu.abs().max().item())

    # --- short training of both formulations ---
    grid_x, grid_t = _grid()
    batch = fixed_batch(device)
    results = {}
    for name, derivative_bc in (("A", False), ("B", True)):
        print(f"formulation {name}, seed {args.seed}, {args.epochs} iterations on {device}", flush=True)
        # Loss of the untrained network on the fixed validation batch. `train` seeds itself, so
        # this is the initialisation of the run below, and that run is not affected by it.
        untrained = pinn.train(n_epochs=0, derivative_bc=derivative_bc, seed=args.seed, verbose=False,
                               device=device)
        fixed_initial = fixed_batch_loss(untrained, batch, derivative_bc)
        del untrained

        timer = StepTimer(device, block=25, warmup=50)
        reset_peak_memory(device)
        synchronize(device)
        t0 = time.perf_counter()
        model, history = pinn.train(n_epochs=args.epochs, derivative_bc=derivative_bc, seed=args.seed,
                                    verbose=False, return_history=True, device=device, timer=timer)
        synchronize(device)
        train_wall_s = time.perf_counter() - t0
        train_memory = memory_stats(device)
        fixed_final = fixed_batch_loss(model, batch, derivative_bc)  # same points as fixed_initial

        check(f"{name}: every parameter is on {device.type}",
              all(p.device.type == device.type for p in model.parameters()))
        check(f"{name}: all loss components are finite",
              _finite(history) and _finite(fixed_initial) and _finite(fixed_final))
        check(f"{name}: loss decreases on the fixed validation batch",
              fixed_final["loss"] < fixed_initial["loss"],
              fixed_batch_initial_loss=fixed_initial["loss"], fixed_batch_final_loss=fixed_final["loss"],
              training_batch_loss_first=history[0]["loss"], training_batch_loss_last=history[-1]["loss"])

        reset_peak_memory(device)
        synchronize(device)
        t0 = time.perf_counter()
        metrics = diagnostics.all_metrics(model, device=device)
        synchronize(device)
        evaluation_s = time.perf_counter() - t0
        eval_memory = memory_stats(device)
        check(f"{name}: diagnostics are finite", _finite(metrics),
              relative_l2_u=metrics["accuracy"]["relative_l2_u"])

        # --- checkpoint written from the device, loaded and evaluated on CPU ---
        ckpt = runlib.safe_output_path(run_dir / "checkpoints" / f"{name}_seed{args.seed}.pt",
                                       args.overwrite)
        pinn.save_checkpoint(model, ckpt)
        on_cpu_model = pinn.load_checkpoint(ckpt, "cpu")
        check(f"{name}: checkpoint loads onto CPU",
              all(p.device.type == "cpu" for p in on_cpu_model.parameters()))
        with torch.no_grad():
            u_dev = model(grid_x.to(device), grid_t.to(device)).cpu()
            u_cpu = on_cpu_model(grid_x, grid_t)
        diff = (u_dev - u_cpu).abs().max().item()
        check(f"{name}: CPU evaluation of the checkpoint agrees with the device", diff < TOL_FORWARD,
              max_abs_difference=diff, tolerance=TOL_FORWARD,
              relative_l2_u_cpu=diagnostics.accuracy_metrics(on_cpu_model)["relative_l2_u"])

        results[name] = dict(
            epochs=args.epochs, seed=args.seed, history=history, metrics=metrics,
            fixed_batch_initial_loss=fixed_initial["loss"], fixed_batch_final_loss=fixed_final["loss"],
            fixed_batch=dict(generator_seed=FIXED_BATCH_SEED, points=dict(pde=2000, ic=200, bc=100),
                             initial=fixed_initial, final=fixed_final),
            timing=dict(train_wall_s=train_wall_s, optimization_step=timer.summary(),
                        evaluation_s=evaluation_s, inference=time_inference(model, device)),
            memory=dict(training=train_memory, evaluation=eval_memory))

    passed = all(c["passed"] for c in checks)
    summary = dict(passed=passed, run_dir=str(run_dir), provenance=runlib.provenance(args.device, device),
                   note="Smoke test only: errors after a few iterations are not results, and these "
                        "timings include start-up effects and are not a benchmark.",
                   checks=checks, runs=results)
    runlib.write_json(summary_path, summary, args.overwrite)

    print(f"\ntiming and memory on {device} ({args.epochs} iterations, not a benchmark)")
    for name, r in results.items():
        tm, step = r["timing"], r["timing"]["optimization_step"]["median_step_s"]
        print(f"  {name}: train wall {tm['train_wall_s']:.2f} s | median step "
              f"{'n/a' if step is None else f'{step * 1e3:.2f} ms'} | evaluation {tm['evaluation_s']:.3f} s"
              f" | inference {tm['inference']['median_s'] * 1e3:.3f} ms")
        for phase, m in r["memory"].items():
            if m["backend"] == "cuda":
                print(f"     CUDA {phase}: peak allocated {m['peak_allocated_bytes'] / 2**20:.1f} MiB, "
                      f"peak reserved {m['peak_reserved_bytes'] / 2**20:.1f} MiB")
            elif m["backend"] == "mps":
                print(f"     MPS {phase} (point-in-time, not a peak): allocated "
                      f"{m['current_allocated_bytes'] / 2**20:.1f} MiB, driver "
                      f"{m['driver_allocated_bytes'] / 2**20:.1f} MiB")
    n_failed = sum(not c["passed"] for c in checks)
    print(f"\n{len(checks) - n_failed}/{len(checks)} checks passed on {device}; summary: {summary_path}")
    return summary


if __name__ == "__main__":
    sys.exit(0 if main()["passed"] else 1)
